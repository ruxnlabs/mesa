// SPDX-License-Identifier: MIT
#version 460
layout(location = 0) flat in vec4 color;
layout(location = 1) in vec4 field[30];
layout(location = 0) out vec4 result;

void main()
{
    // Viewports are 32 x 32 at multiples of 32
    vec2 ndc = mod(gl_FragCoord.xy, 32.0) / 16.0 - 1.0;
    bool ok = true;
    for (int k = 0; k < 30; ++k) {
        vec4 want = vec4(ndc * float(k + 1), float(k), (ndc.x + 1.0) / 4.0);
        ok = ok && all(lessThan(abs(field[k] - want), vec4(0.01)));
    }
    result = ok ? color : vec4(1, 0, 0, 1);
}
