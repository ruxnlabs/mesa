// SPDX-License-Identifier: MIT
#version 460
layout(location = 0)  flat in uvec4 v0;
layout(location = 1)  flat in uvec4 v1;
layout(location = 2)  flat in uvec4 v2;
layout(location = 3)  flat in uvec4 v3;
layout(location = 4)  flat in uvec4 v4;
layout(location = 5)  flat in uvec4 v5;
layout(location = 6)  flat in uvec4 v6;
layout(location = 7)  flat in uvec4 v7;
layout(location = 8)  flat in uvec4 v8;
layout(location = 9)  flat in uvec4 v9;
layout(location = 10) flat in uvec4 v10;
layout(location = 11) flat in uvec4 v11;
layout(location = 12) flat in uvec4 v12;
layout(location = 13) flat in uvec4 v13;
layout(location = 14) flat in uvec4 v14;
layout(location = 15) flat in uvec4 v15;
layout(location = 16) flat in uvec4 v16;
layout(location = 17) flat in uvec4 v17;
layout(location = 18) flat in uvec4 v18;
layout(location = 19) flat in uvec4 v19;
layout(location = 20) flat in uvec4 v20;
layout(location = 21) flat in uvec4 v21;
layout(location = 22) flat in uvec4 v22;
layout(location = 23) flat in uvec4 v23;
layout(location = 24) flat in uvec4 v24;
layout(location = 25) flat in uvec4 v25;
layout(location = 26) flat in uvec4 v26;
layout(location = 27) flat in uvec4 v27;
layout(location = 28) flat in uvec4 v28;
layout(location = 29) flat in uvec4 v29;
layout(location = 30) flat in uvec4 v30;
layout(location = 0) out vec4 colour;

uvec4 mk(uint k, uint s) {
   uint a = (k * 0x9e3779b9u) ^ s;
   uint b = (a ^ 0x55aa55aau) * (k + 3u);
   uint c = (a * 0x45d9f3bu) ^ (k * 0x10001u);
   uint d = ((a << 5u) | (a >> 27u)) ^ (b + 0x1357u);
   return uvec4(a, b, c, d);
}

void main() {
   const uint s = (2u << 16u) | 2199u;
   bool ok = true;
   ok = ok && (v0  == mk(0u,  s)) && (v1  == mk(1u,  s)) && (v2  == mk(2u,  s));
   ok = ok && (v3  == mk(3u,  s)) && (v4  == mk(4u,  s)) && (v5  == mk(5u,  s));
   ok = ok && (v6  == mk(6u,  s)) && (v7  == mk(7u,  s)) && (v8  == mk(8u,  s));
   ok = ok && (v9  == mk(9u,  s)) && (v10 == mk(10u, s)) && (v11 == mk(11u, s));
   ok = ok && (v12 == mk(12u, s)) && (v13 == mk(13u, s)) && (v14 == mk(14u, s));
   ok = ok && (v15 == mk(15u, s)) && (v16 == mk(16u, s)) && (v17 == mk(17u, s));
   ok = ok && (v18 == mk(18u, s)) && (v19 == mk(19u, s)) && (v20 == mk(20u, s));
   ok = ok && (v21 == mk(21u, s)) && (v22 == mk(22u, s)) && (v23 == mk(23u, s));
   ok = ok && (v24 == mk(24u, s)) && (v25 == mk(25u, s)) && (v26 == mk(26u, s));
   ok = ok && (v27 == mk(27u, s)) && (v28 == mk(28u, s)) && (v29 == mk(29u, s));
   ok = ok && (v30 == mk(30u, s));
   colour = ok ? vec4(1.0, 0.0, 0.0, 1.0) : vec4(0.0, 0.0, 1.0, 1.0);
}
