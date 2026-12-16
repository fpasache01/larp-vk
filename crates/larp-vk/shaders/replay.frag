#version 450
#extension GL_EXT_nonuniform_qualifier : require

layout(set = 0, binding = 0) uniform texture2D textures[];
layout(set = 2, binding = 0) uniform sampler samplers[];

layout(push_constant) uniform Root {
    uint texture_index;
    uint sampler_index;
    vec4 tint;
} root;

layout(location = 0) out vec4 out_color;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(
        sampler2D(
            textures[nonuniformEXT(root.texture_index)],
            samplers[nonuniformEXT(root.sampler_index)]),
        0);
    vec4 c = texelFetch(
        sampler2D(
            textures[nonuniformEXT(root.texture_index)],
            samplers[nonuniformEXT(root.sampler_index)]),
        p % size,
        0);
    out_color = c * root.tint;
}
