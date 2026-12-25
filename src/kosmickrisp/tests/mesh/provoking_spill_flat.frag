// SPDX-License-Identifier: MIT
#version 460
layout(location = 0) flat in vec4 field[31];
layout(location = 0) out vec4 result;

void main()
{
    bool ok = true;
    for (int k = 0; k < 31; ++k)
        ok = ok && field[k].rgb == field[0].rgb && field[k].a == field[0].a + float(k * k);
    result = ok ? vec4(field[0].rgb, 1) : vec4(1, 0, 0, 1);
}
