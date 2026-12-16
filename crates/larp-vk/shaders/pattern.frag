#version 450

layout(location = 0) out vec4 out_color;

void main() {
    uvec2 p = uvec2(gl_FragCoord.xy);
    uint h = (p.x * 73u + p.y * 151u + ((p.x * p.y) >> 3)) & 7u;
    // Only exact 0/1 channel values so all drivers quantize to 0/255 identically.
    out_color = vec4(
        float((h & 1u) != 0u),
        float((h & 2u) != 0u),
        float((h & 4u) != 0u),
        1.0);
}
