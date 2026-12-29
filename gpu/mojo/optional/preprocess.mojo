from algorithm import parallelize
from memory import load
from sys import sizeof

alias CHANNELS = 3


fn normalize_channel(value: UInt8, mean: Float32, inv_std: Float32) -> Float32:
    return (Float32(value) / 255.0 - mean) * inv_std


fn rgb_to_chw_plane(rgb: DTypePointer[DType.uint8], out: DTypePointer[DType.float32], pixels: Int, channel: Int, mean: Float32, inv_std: Float32):
    @parameter
    fn process(i: Int):
        out[i] = normalize_channel(rgb[i * CHANNELS + channel], mean, inv_std)
    parallelize[process](pixels)
