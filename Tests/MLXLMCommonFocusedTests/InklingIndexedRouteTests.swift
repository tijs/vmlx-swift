#if canImport(Metal)
import MLX
import MLXNN
import XCTest
@testable import MLXLLM

final class InklingIndexedRouteTests: XCTestCase {
    func testCompactPrefillRestoresOriginalRouteOrder() throws {
        try XCTSkipUnless(GPU.deviceInfo().architecture == "applegpu_g13s")
        let layer = Inkling2SwitchMLP(Inkling2LoopConfiguration())
        // Different codes across experts with repeated expert IDs
        // across tokens exercise both permutations.
        for projection in [layer.gateUp, layer.down] {
            let width = projection.inputDims
            let rows = projection.codes.dim(1)
            let shape = [128, rows, width / 64]
            let size = 128 * rows * (width / 16)
            let codes = (arange(size, dtype: .uint32) * UInt32(2654435761))
                .reshaped([128, rows, width / 16])
            let scales = MLXArray.full(shape, values: MLXArray(Float(0.0078125))).asType(.bfloat16)
            let biases = MLXArray.full(shape, values: MLXArray(Float(-0.01171875))).asType(.bfloat16)
            try projection.update(parameters: ModuleParameters.unflattened([
                "codes": codes, "block_scales": scales, "affine_biases": biases,
            ]), verify: .noUnusedKeys)
        }
        let x = sin(arange(32 * 2304, dtype: .float32) * Float(0.019))
            .reshaped([32, 2304]).asType(.bfloat16)
        let slots: [UInt32] = (0..<256).map { i in UInt32((i * 37 + i / 8) % 128) }
        let indices = MLXArray(slots).reshaped([32, 8])
        let weights = (arange(256, dtype: .float32) / Float(2048)).reshaped([32, 8])
        let direct = layer(x, indices, weights)
        // Each 16-token half takes the materialized sort and unsort path.
        let reference = concatenated([layer(x[..<16], indices[..<16], weights[..<16]),
                                      layer(x[16...], indices[16...], weights[16...])], axis: 0)
        let values = direct.asType(.float32).asArray(Float.self)
        XCTAssertGreaterThan(Set(values).count, 16)
        XCTAssertTrue(values == reference.asType(.float32).asArray(Float.self))
    }
}
#endif
