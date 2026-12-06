import Foundation
import MLX
import MLXLMCommon
import XCTest
@testable import MLXLLM

/// Explicit supervised numerical dump, never part of ordinary unit execution.
final class InklingFullWeightProbeTests: XCTestCase {
    func testPinnedFullWeightLogitDump() throws {
        let env = ProcessInfo.processInfo.environment
        guard env["VMLX_INKLING_FULL_PROBE"] == "1" else {
            throw XCTSkip("Full checkpoint requires an exclusive supervised session")
        }
        let modelPath = try XCTUnwrap(env["VMLX_INKLING_PROBE_MODEL"])
        let tokenPath = try XCTUnwrap(env["VMLX_INKLING_PROBE_TOKENS"])
        let outputPath = try XCTUnwrap(env["VMLX_INKLING_PROBE_OUTPUT"])
        _ = try XCTUnwrap(env["BENCH_ADMITTED_CONFIG_SHA256"])
        let output = URL(fileURLWithPath: outputPath)
        guard !FileManager.default.fileExists(atPath: output.path) else {
            throw NSError(domain: "InklingProbe", code: 1, userInfo: [NSLocalizedDescriptionKey: "Choose a fresh output directory"])
        }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        var record: [String: Any] = ["status": "loading", "scope": "Native numerical dump only; reference comparison is separate"]
        func checkpoint() throws {
            try JSONSerialization.data(withJSONObject: record, options: [.prettyPrinted, .sortedKeys])
                .write(to: output.appendingPathComponent("record.json"), options: .atomic)
        }
        try checkpoint()
        try Device.withDefaultDevice(.gpu) {
            let directory = URL(fileURLWithPath: modelPath)
            let configData = try Data(contentsOf: directory.appendingPathComponent("config.json"))
            let config = try JSONDecoder().decode(Inkling2LoopConfiguration.self, from: configData)
            let base = try JSONDecoder().decode(BaseConfiguration.self, from: configData)
            let ids = try JSONDecoder().decode([Int].self, from: Data(contentsOf: URL(fileURLWithPath: tokenPath)))
            let budget = Int(env["VMLX_INKLING_PROBE_MAX_GREEDY"] ?? "8") ?? 0
            let stop = env["VMLX_INKLING_PROBE_STOP_ID"].flatMap(Int.init)
            guard (8...256).contains(budget), stop.map({ (0..<config.text.unpaddedVocab).contains($0) }) ?? true,
                !ids.isEmpty, ids.count + budget <= 4096,
                ids.allSatisfy({ 0 <= $0 && $0 < config.text.unpaddedVocab }) else {
                throw NSError(domain: "InklingProbe", code: 2)
            }
            Memory.cacheLimit = 536_870_912
            Memory.memoryLimit = 24_051_816_857
            let workingSet = GPU.maxRecommendedWorkingSetBytes() ?? Int.max
            let target = try XCTUnwrap(modelResidencyWiredTarget(modelBytes: 19_526_043_704,
                workingSet: workingSet, physicalMemory: Int(ProcessInfo.processInfo.physicalMemory)))
            guard setModelResidencyWiredLimit(target) else {
                throw NSError(domain: "InklingProbe", code: 3)
            }
            let model = Inkling2LoopModel(config)
            // Match LLMModelFactory: do not infer a second quantization layout
            // from packed vocabulary rows when the bundle declares its own.
            try loadWeights(modelDirectory: directory, model: model,
                            perLayerQuantization: base.perLayerQuantization)
            eval(model)
            let probeShape = model.language.model.embed(MLXArray([Int32(ids[0])])).shape
            record["loaded_embedding_shape"] = probeShape
            try checkpoint()
            guard probeShape == [1, config.text.hidden] else {
                throw NSError(domain: "InklingProbe", code: 6, userInfo: [
                    NSLocalizedDescriptionKey: "Loaded embedding row has shape \(probeShape); refusing invalid raw oracle"
                ])
            }
#if canImport(CryptoKit) && canImport(Darwin)
            if env["VMLX_INKLING_CARTRIDGE_PROBE"] == "1" {
                try cartridgeProbe(model, ids: ids, directory: directory, output: output, env: env)
                return
            }
#endif
            let tokens = MLXArray(ids.map(Int32.init), [1, ids.count])
            let cache = model.newCache(parameters: nil)
            var logits = model(tokens, cache: cache)[0..., -1, 0...]
            eval(logits)
            if env["VMLX_INKLING_TRACE_LAYERS"] == "1" {
                // Test-only transparent replay of the native schedule. Validate
                // its final result against the ordinary public forward above.
                let text = model.language.model, t = config.text
                let traceCache = model.newCache(parameters: nil)
                var x = text.embedNorm(text.embed(tokens)), blocks: [MLXArray] = []
                var preLoop: (MLXArray, [MLXArray])?, previous: ([MLXArray], MLXArray)?
                var captures: [String: MLXArray] = [:]
                for (visit, physical) in t.schedule.enumerated() {
                    if physical == t.loop.coreStart {
                        if let saved = preLoop {
                            previous = (Array(blocks.dropFirst(saved.1.count + 1)), x)
                            x = saved.0; blocks = saved.1
                        } else { preLoop = (x, blocks) }
                    }
                    let messages: MLXArray?
                    if let previous, physical < t.loop.coreEnd {
                        messages = text.messageInput(previous.0, previous.1, layer: physical - t.loop.coreStart)
                    } else { messages = nil }
                    captures[String(format: "visit-%02d", visit)] = x
                    x = try text.layers[physical](x, blocks: &blocks,
                        cache: traceCache[visit] as? Inkling2VisitCache, messages: messages)
                }
                let prehead = text.norm(text.finalInput(blocks, x)[.ellipsis, 0, 0...])
                captures["prehead-f32"] = prehead
                let rounded = prehead.asType(text.embedNorm.weight.dtype)
                captures["visit-48"] = rounded
                let head = model.language.head.weight.asType(.float32).T
                let cap = config.text.logitCap
                func project(_ hidden: MLXArray) -> MLXArray {
                    let raw = matmul(hidden.asType(.float32), head)
                    return (tanh(raw / cap) * cap)[0..., -1, 0..<model.vocabularySize]
                }
                let replay = project(rounded)
                eval(replay)
                record["trace_replay_max_abs_error"] = max(abs(replay - logits)).item(Float.self)
                XCTAssertLessThan(max(abs(replay - logits)).item(Float.self), 1e-5)
                captures["logits-f32-prehead"] = project(prehead)
                try save(arrays: captures, url: output.appendingPathComponent("layer-captures.safetensors"))
            }
            let single = model.newCache(parameters: nil)
            var chunked: MLXArray?
            for id in ids {
                chunked = model(MLXArray([Int32(id)], [1,1]), cache: single)[0..., -1, 0...]
                eval(chunked!)
            }
            try save(arrays: ["logits": chunked!], url: output.appendingPathComponent("single-token-prefill.safetensors"))
            record["prefill_max_abs_error"] = max(abs(logits - chunked!)).item(Float.self)
            record["single_token_prefill_greedy"] = argMax(chunked!, axis: -1).item(Int.self)
            record["prefill_offsets"] = cache.map(\.offset)
            record["single_token_offsets"] = single.map(\.offset)
            guard cache.count == 48, single.count == 48,
                (cache + single).allSatisfy({ $0.offset == ids.count && $0.state.count == 6 }) else {
                throw NSError(domain: "InklingProbe", code: 4)
            }
            var greedy: [Int] = []
            record["status"] = "running"
            record["greedy_limit"] = budget
            for step in 0..<budget {
                eval(logits)
                guard all(isFinite(logits)).item(Bool.self) else {
                    throw NSError(domain: "InklingProbe", code: 5)
                }
                let next = argMax(logits, axis: -1).item(Int.self)
                greedy.append(next)
                // Keep all generated IDs, but bound vocabulary-wide logit dumps.
                if step < 8 {
                    try save(arrays: ["logits": logits], url: output.appendingPathComponent(String(format: "logits-%02d.safetensors", step)))
                }
                record["greedy_ids"] = greedy
                record["cache_offsets"] = cache.map(\.offset)
                try checkpoint()
                if step >= 7, let stop, greedy.contains(stop) { break }
                if step + 1 < budget {
                    logits = model(MLXArray([Int32(next)], [1,1]), cache: cache)[0..., -1, 0...]
                }
            }
            record["status"] = "completed"
            try checkpoint()
        }
    }
}

#if canImport(CryptoKit) && canImport(Darwin)
extension InklingFullWeightProbeTests {
    /// Real-model research probe. The public model path never accepts changed-prefix cartridges.
    fileprivate func cartridgeProbe(_ model: Inkling2LoopModel, ids: [Int], directory: URL,
                                    output: URL, env: [String:String]) throws {
        typealias C = InklingVisitCartridge
        func now() -> Double { ProcessInfo.processInfo.systemUptime }
        func identity(_ prefix: [Int]) throws -> C.Identity {
            func hash(_ name: String) throws -> String { C.digest(try Data(contentsOf:directory.appendingPathComponent(name))) }
            return try .init(model:hash("checksums.json"),tokenizer:hash("tokenizer.json"),template:hash("chat_template.jinja"),
                             precision:model.cacheStorageDTypeIdentity ?? "unknown",computation:model.cacheComputationIdentity ?? "unknown",
                             owner:"synthetic-cartridge-test",tokens:prefix.map(Int32.init))
        }
        func forward(_ input: ArraySlice<Int>, _ cache: [KVCache]) throws -> MLXArray {
            guard !input.isEmpty else { throw C.Failure.incompatible }
            return try withError { let l = model(MLXArray(input.map(Int32.init),[1,input.count]),cache:cache)[0..., -1, 0...]; eval(l); return l }
        }
        func trace(_ initial: MLXArray, _ cache: [KVCache]) throws -> ([Int],[String]) {
            var l = initial, ids:[Int]=[], hashes:[String]=[]
            for i in 0..<256 {
                try Task.checkCancellation()
                guard all(isFinite(l)).item(Bool.self) else { throw C.Failure.malformed }
                let tok = argMax(l,axis:-1).item(Int.self); ids.append(tok)
                if i < 8 { hashes.append(C.digest(l.asData().data)) }
                if tok == 200006 { return (ids,hashes) }
                l = try forward([tok][...],cache)
            }
            throw C.Failure.incompatible
        }
        let prefix = Array(ids.dropLast(4)), tail = ids.suffix(4), id = try identity(prefix)
        let raw = model.newCache(parameters:nil), start=now(); _ = try forward(prefix[...],raw)
        let prefill=now()-start, t1=now(); let (bytes, receipt) = try C.capture(raw,identity:id)
        let packed=now()-t1
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at:tmp,withIntermediateDirectories:false,attributes:[.posixPermissions:0o700])
        defer { try? FileManager.default.removeItem(at:tmp) }
        let url=tmp.appendingPathComponent("private-cartridge"), t2=now(); try C.publish(bytes,to:url)
        let write=now()-t2
        let reference = try trace(forward(tail,raw),raw)
        var mounts: [[String:Any]]=[]
        for disk in [false,true,true] {
            let t=now(), fresh=model.newCache(parameters:nil)
            let input = disk ? try C.read(url,receipt:receipt) : bytes
            try C.mount(input,receipt:receipt,expected:id,fresh:fresh)
            let latency=now()-t
            let result = try trace(forward(tail,fresh),fresh)
            XCTAssertEqual(result.0,reference.0); XCTAssertEqual(result.1,reference.1)
            mounts.append(["source":disk ? "disk":"ram","mount_s":latency,"ids_equal":result.0==reference.0,
                           "first_8_logits_bit_exact":result.1==reference.1])
        }
        // Isolate reuse cost through the first generated ID. A warm file read
        // is not claimed to be a cold physical SSD read. Alternate order.
        var samples = [String:[Double]]()
        for pass in 0..<10 {
            let order = pass.isMultiple(of:2) ? ["raw","ram","file"] : ["file","ram","raw"]
            for mode in order {
                let t=now(), fresh=model.newCache(parameters:nil)
                if mode=="raw" { _=try forward(prefix[...],fresh) }
                else { try C.mount(mode=="file" ? C.read(url,receipt:receipt) : bytes,receipt:receipt,expected:id,fresh:fresh) }
                let next=try forward(tail,fresh); let first=argMax(next,axis:-1).item(Int.self)
                samples[mode,default:[]].append(now()-t);XCTAssertEqual(first,reference.0.first)
            }
        }
        var record:[String:Any]=["status":"completed", "prefix_tokens":prefix.count,"tail":4,"raw_prefix_s":prefill,
                                 "encode_s":packed,"write_s":write,"cartridge_bytes":bytes.count,"payload_sha256":receipt.sha256,
                                 "greedy_ids":reference.0,"logit_sha256":reference.1,"mounts":mounts,"warm_to_first_id_s":samples]
        if let sourcePath=env["VMLX_INKLING_SPLICE_SOURCE"], let seam=Int(env["VMLX_INKLING_SPLICE_SEAM"] ?? "") {
            let old = try JSONDecoder().decode([Int].self,from:Data(contentsOf:URL(fileURLWithPath:sourcePath)))
            guard ids.count==old.count, seam>0, ids[..<seam] != old[..<seam], ids[seam...] == old[seam...] else { throw C.Failure.incompatible }
            var rows:[[String:Any]]=[]
            for keep in [64,32,16,8,4] {
                let end=ids.count-keep; guard end-seam>=4 else {continue}
                let original=model.newCache(parameters:nil), updated=model.newCache(parameters:nil), control=model.newCache(parameters:nil)
                // Match chunking: new prefix + common file span + replay tail. No dense-vs-chunked confound.
                _ = try forward(old[..<seam],original); _ = try forward(old[seam..<end],original)
                _ = try forward(ids[..<seam],updated); _ = try forward(ids[..<seam],control); _ = try forward(ids[seam..<end],control)
                for (source,destination) in zip(original,updated) {
                    guard let src=source as? Inkling2VisitCache, let dst=destination as? Inkling2VisitCache else {throw C.Failure.incompatible}
                    let a=src.state,b=dst.state
                    // This deliberately narrow prototype excludes rolled local windows and unequal offsets.
                    guard a.count==6,b.count==6,a[0].dim(2)==end,b[0].dim(2)==seam else {throw C.Failure.incompatible}
                    dst.state=(0..<2).map { concatenated([b[$0],a[$0][.ellipsis,seam..<end,0...]],axis:2) } + Array(a[2...]); dst.metaState=src.metaState
                }
                let l=try forward(ids[end...],updated), r=try forward(ids[end...],control)
                let delta=max(abs(l-r)).item(Float.self), same=l.asData().data==r.asData().data
                let got=try trace(l,updated),want=try trace(r,control)
                let mismatch=zip(got.0,want.0).enumerated().first(where:{ $0.element.0 != $0.element.1 })?.offset
                rows.append(["tail":keep,"seam":seam,"max_abs_logit_delta":delta,"initial_logits_bit_exact":same,
                             "greedy_ids":got.0,"raw_ids":want.0,"first_greedy_mismatch":mismatch ?? (got.0.count==want.0.count ? -1 : min(got.0.count,want.0.count))])
            }
            record["changed_prefix_splice"]=rows
        }
        try JSONSerialization.data(withJSONObject:record,options:[.prettyPrinted,.sortedKeys]).write(to:output.appendingPathComponent("cartridge-result.json"),options:.atomic)
    }
}
#endif
