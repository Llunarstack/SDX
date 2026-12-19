// Straight-alpha composite: out = fg * a + bg * (1 - a). One thread per pixel.
RWStructuredBuffer<float> Fg : register(u0);
RWStructuredBuffer<float> Bg : register(u1);
RWStructuredBuffer<float> Out : register(u2);
cbuffer Params : register(b0) {
    uint Width;
    uint Height;
};

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= Width || id.y >= Height) {
        return;
    }
    uint pix = id.y * Width + id.x;
    uint i = pix * 4;
    float a = saturate(Fg[i + 3]);
    Out[i + 0] = Fg[i + 0] * a + Bg[i + 0] * (1.0 - a);
    Out[i + 1] = Fg[i + 1] * a + Bg[i + 1] * (1.0 - a);
    Out[i + 2] = Fg[i + 2] * a + Bg[i + 2] * (1.0 - a);
    Out[i + 3] = a + Bg[i + 3] * (1.0 - a);
}
