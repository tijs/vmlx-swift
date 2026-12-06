#if canImport(CryptoKit) && canImport(Darwin)
import Foundation
import MLX
import MLXLMCommon
@testable import MLXLLM
import XCTest

final class InklingVisitCartridgeTests: XCTestCase {
    typealias Cartridge = InklingVisitCartridge
    func identity(_ tokens: [Int32], _ owner: String = "alice") -> Cartridge.Identity {
        .init(model:"weight-hash",tokenizer:"tok-hash",template:"tmpl-hash",precision:"bf16",computation:"step128",owner:owner,tokens:tokens)
    }
    func testIntegrityIdentityIsolationAndImmutablePublication() throws {
        try Device.withDefaultDevice(.cpu) {
            let id = identity([2,4,8]), dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:false,attributes:[.posixPermissions:0o700]);defer { try? FileManager.default.removeItem(at:dir) }
            let file = dir.appendingPathComponent("snapshot"), fresh = { (0..<48).map { _ in Inkling2VisitCache() } }
            let original = fresh()
            for (i,visit) in original.enumerated() {
                visit.state = Array(repeating:MLXArray.full([1,1,3,2], values:MLXArray(Float(i))),count:2)
                    + Array(repeating:MLXArray.ones([1,3,2]),count:4)
            }
            let (data, receipt) = try Cartridge.capture(original,identity:id)
            try Cartridge.publish(data,to:file); XCTAssertThrowsError(try Cartridge.publish(data,to:file))
            XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath:dir.path),["snapshot"])
            let restored = fresh(); try Cartridge.mount(Cartridge.read(file,receipt:receipt),receipt:receipt,expected:id,fresh:restored)
            XCTAssertEqual(restored.map(\.offset),Array(repeating:3,count:48))
            XCTAssertEqual(restored[47].state[0].asData().data,original[47].state[0].asData().data)
            restored[47].state = []; XCTAssertEqual(original[47].offset,3)
            var corrupt = data; corrupt[corrupt.count-1] ^= 1
            for invalid in [corrupt, Data(data.dropLast())] { let empty = fresh(); XCTAssertThrowsError(try Cartridge.mount(invalid,receipt:receipt,expected:id,fresh:empty)); XCTAssertTrue(empty.allSatisfy { $0.state.isEmpty }) }
            for wrong in [identity([2,5,8]), identity([2,4,8],"bob")] { XCTAssertThrowsError(try Cartridge.mount(data,receipt:receipt,expected:wrong,fresh:fresh())) }
            let wrongPolicy = (0..<48).map { _ in Inkling2VisitCache(window:1) }
            XCTAssertThrowsError(try Cartridge.mount(data,receipt:receipt,expected:id,fresh:wrongPolicy));XCTAssertTrue(wrongPolicy.allSatisfy{$0.state.isEmpty})
            let short = dir.appendingPathComponent("truncated")
            try Data(data.dropLast()).write(to:short); XCTAssertThrowsError(try Cartridge.read(short,receipt:receipt))
            XCTAssertThrowsError(try Cartridge.mount(data,receipt:receipt,expected:id,fresh:original))
        }
    }
    func testPrecancelledPublicationLeavesNoFile() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at:dir,withIntermediateDirectories:false);defer {try? FileManager.default.removeItem(at:dir)}
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            try Cartridge.publish(Data([1,2]),to:dir.appendingPathComponent("visible"))
        }
        do { try await task.value; XCTFail("published after cancellation") } catch is CancellationError {}
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath:dir.path),[])
    }

}
#endif
