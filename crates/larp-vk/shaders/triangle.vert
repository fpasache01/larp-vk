#version 450
layout(location = 0) out vec3 out_color;

void main() {
    vec2 positions[3] = vec2[3](
        vec2(0.0, -0.55),
        vec2(0.55, 0.55),
        vec2(-0.55, 0.55)
    );
    vec3 colors[3] = vec3[3](
        vec3(1.0, 0.25, 0.15),
        vec3(0.15, 1.0, 0.35),
        vec3(0.2, 0.4, 1.0)
    );
    gl_Position = vec4(positions[gl_VertexIndex], 0.0, 1.0);
    out_color = colors[gl_VertexIndex];
}
