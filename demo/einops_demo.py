import torch
from einops import rearrange, einsum
import einx

def example2():
    images = torch.randn(64, 128, 128, 3) # (batch, height, width, channel)
    dim_by = torch.linspace(start=0.0, end=1.0, steps=10)

    ## Reshape and multiply
    dim_value = rearrange(dim_by, "dim_value -> 1 dim_value 1 1 1")
    images_rearr = rearrange(images, "b height width channel -> b 1 height width channel")  # 64, 1, 128, 128, 3
    dimmed_images = images_rearr * dim_value

    print(dimmed_images.shape)

    ## Or in one go:
    dimmed_images = einsum(
        images, dim_by, "batch height width channel, dim_value -> batch dim_value height width channel"
    )

    print(dimmed_images.shape)


def example3_1():
    channels_last = torch.randn(64, 32, 32, 3) # (批次、高、宽、通道)
    B = torch.randn(32*32, 32*32)

    ## 重排图像张量,以便混合全部像素
    channels_last_flat = channels_last.view(  -1, channels_last.size(1) * channels_last.size(2), channels_last.size(3) )

    channels_first_flat = channels_last_flat.transpose(1, 2)
    channels_first_flat_transformed = channels_first_flat @ B.T
    channels_last_flat_transformed = channels_first_flat_transformed.transpose(1,  2)
    channels_last_transformed = channels_last_flat_transformed.view(*channels_last.shape)


def example3_2():
    channels_last = torch.randn(64, 32, 32, 3) # (批次、高、宽、通道)
    B = torch.randn(32*32, 32*32)

    height = width = 32
    ## 用 rearrange 代替繁琐的 torch view 和 transpose 操作
    channels_first = rearrange(  channels_last, "batch height width channel -> batch channel (height width)" )
    channels_first_transformed = einsum(  channels_first, B,  "batch channel pixel_in, pixel_out pixel_in -> batch channel pixel_out" )
    channels_last_transformed = rearrange(  channels_first_transformed,  "batch channel (height width) -> batch height width channel", height=height, width=width )

def example3_3():
    channels_last = torch.randn(64, 32, 32, 3) # (批次、高、宽、通道)
    B = torch.randn(32*32, 32*32)

    height = width = 32
    channels_last_transformed = einx.dot(
        "batch row_in col_in channel, (row_out col_out) (row_in col_in)" "-> batch row_out col_out channel",
        channels_last, B, col_in=width, col_out=width)
