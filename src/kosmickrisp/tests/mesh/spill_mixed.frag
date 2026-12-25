// SPDX-License-Identifier: MIT
#version 460
layout(location = 0)  flat in uvec4 f0;
layout(location = 1)  smooth in vec4 s0;
layout(location = 2)  smooth in vec4 s1;
layout(location = 3)  smooth in vec4 s2;
layout(location = 4)  smooth in vec4 s3;
layout(location = 5)  smooth in vec4 s4;
layout(location = 6)  smooth in vec4 s5;
layout(location = 7)  smooth in vec4 s6;
layout(location = 8)  smooth in vec4 s7;
layout(location = 9)  smooth in vec4 s8;
layout(location = 10) smooth in vec4 s9;
layout(location = 11) smooth in vec4 s10;
layout(location = 12) smooth in vec4 s11;
layout(location = 13) smooth in vec4 s12;
layout(location = 14) smooth in vec4 s13;
layout(location = 15) smooth in vec4 s14;
layout(location = 16) noperspective in vec4 n0;
layout(location = 17) noperspective in vec4 n1;
layout(location = 18) noperspective in vec4 n2;
layout(location = 19) noperspective in vec4 n3;
layout(location = 20) noperspective in vec4 n4;
layout(location = 21) noperspective in vec4 n5;
layout(location = 22) noperspective in vec4 n6;
layout(location = 23) noperspective in vec4 n7;
layout(location = 24) noperspective in vec4 n8;
layout(location = 25) noperspective in vec4 n9;
layout(location = 26) noperspective in vec4 n10;
layout(location = 27) noperspective in vec4 n11;
layout(location = 28) noperspective in vec4 n12;
layout(location = 29) noperspective in vec4 n13;
layout(location = 30) noperspective in vec4 n14;
layout(location = 0) out vec4 colour;

vec4 smooth_val(int k, int v) {
   float fk = float(k);
   if (v == 0)
      return vec4(0.10 + fk * 0.03, 0.90 - fk * 0.02, 0.20 + fk * 0.04, 0.80 - fk * 0.01);
   if (v == 1)
      return vec4(0.80 - fk * 0.02, 0.15 + fk * 0.03, 0.75 - fk * 0.03, 0.20 + fk * 0.04);
   return vec4(0.30 + fk * 0.01, 0.65 - fk * 0.02, 0.90 - fk * 0.04, 0.40 + fk * 0.02);
}

vec4 nopersp_val(int k, int v) {
   float fk = float(k);
   if (v == 0)
      return vec4(0.85 - fk * 0.03, 0.10 + fk * 0.04, 0.65 - fk * 0.02, 0.25 + fk * 0.03);
   if (v == 1)
      return vec4(0.20 + fk * 0.04, 0.80 - fk * 0.03, 0.15 + fk * 0.03, 0.90 - fk * 0.02);
   return vec4(0.55 - fk * 0.02, 0.35 + fk * 0.01, 0.85 - fk * 0.03, 0.10 + fk * 0.04);
}

bool near4(vec4 a, vec4 b) {
   return all(lessThan(abs(a - b), vec4(3e-3)));
}

void main() {
   float nx = gl_FragCoord.x / 128.0 - 1.0;
   float ny = gl_FragCoord.y / 128.0 - 1.0;
   float l2 = (ny + 0.75) / 1.5;
   float l1 = 0.5 * ((1.0 - l2) + nx / 0.75);
   float l0 = 0.5 * ((1.0 - l2) - nx / 0.75);
   float denom = l0 * 1.0 + l1 * 0.25 + l2 * 0.5;
   float p0 = (l0 * 1.0) / denom;
   float p1 = (l1 * 0.25) / denom;
   float p2 = (l2 * 0.5) / denom;

   bool ok = (f0 == uvec4(0x11223344u, 0x55667788u, 0x99aabbccu, 0xddeeff01u));
   ok = ok && near4(s0,  p0*smooth_val(0,0)  + p1*smooth_val(0,1)  + p2*smooth_val(0,2));
   ok = ok && near4(s1,  p0*smooth_val(1,0)  + p1*smooth_val(1,1)  + p2*smooth_val(1,2));
   ok = ok && near4(s2,  p0*smooth_val(2,0)  + p1*smooth_val(2,1)  + p2*smooth_val(2,2));
   ok = ok && near4(s3,  p0*smooth_val(3,0)  + p1*smooth_val(3,1)  + p2*smooth_val(3,2));
   ok = ok && near4(s4,  p0*smooth_val(4,0)  + p1*smooth_val(4,1)  + p2*smooth_val(4,2));
   ok = ok && near4(s5,  p0*smooth_val(5,0)  + p1*smooth_val(5,1)  + p2*smooth_val(5,2));
   ok = ok && near4(s6,  p0*smooth_val(6,0)  + p1*smooth_val(6,1)  + p2*smooth_val(6,2));
   ok = ok && near4(s7,  p0*smooth_val(7,0)  + p1*smooth_val(7,1)  + p2*smooth_val(7,2));
   ok = ok && near4(s8,  p0*smooth_val(8,0)  + p1*smooth_val(8,1)  + p2*smooth_val(8,2));
   ok = ok && near4(s9,  p0*smooth_val(9,0)  + p1*smooth_val(9,1)  + p2*smooth_val(9,2));
   ok = ok && near4(s10, p0*smooth_val(10,0) + p1*smooth_val(10,1) + p2*smooth_val(10,2));
   ok = ok && near4(s11, p0*smooth_val(11,0) + p1*smooth_val(11,1) + p2*smooth_val(11,2));
   ok = ok && near4(s12, p0*smooth_val(12,0) + p1*smooth_val(12,1) + p2*smooth_val(12,2));
   ok = ok && near4(s13, p0*smooth_val(13,0) + p1*smooth_val(13,1) + p2*smooth_val(13,2));
   ok = ok && near4(s14, p0*smooth_val(14,0) + p1*smooth_val(14,1) + p2*smooth_val(14,2));

   ok = ok && near4(n0,  l0*nopersp_val(0,0)  + l1*nopersp_val(0,1)  + l2*nopersp_val(0,2));
   ok = ok && near4(n1,  l0*nopersp_val(1,0)  + l1*nopersp_val(1,1)  + l2*nopersp_val(1,2));
   ok = ok && near4(n2,  l0*nopersp_val(2,0)  + l1*nopersp_val(2,1)  + l2*nopersp_val(2,2));
   ok = ok && near4(n3,  l0*nopersp_val(3,0)  + l1*nopersp_val(3,1)  + l2*nopersp_val(3,2));
   ok = ok && near4(n4,  l0*nopersp_val(4,0)  + l1*nopersp_val(4,1)  + l2*nopersp_val(4,2));
   ok = ok && near4(n5,  l0*nopersp_val(5,0)  + l1*nopersp_val(5,1)  + l2*nopersp_val(5,2));
   ok = ok && near4(n6,  l0*nopersp_val(6,0)  + l1*nopersp_val(6,1)  + l2*nopersp_val(6,2));
   ok = ok && near4(n7,  l0*nopersp_val(7,0)  + l1*nopersp_val(7,1)  + l2*nopersp_val(7,2));
   ok = ok && near4(n8,  l0*nopersp_val(8,0)  + l1*nopersp_val(8,1)  + l2*nopersp_val(8,2));
   ok = ok && near4(n9,  l0*nopersp_val(9,0)  + l1*nopersp_val(9,1)  + l2*nopersp_val(9,2));
   ok = ok && near4(n10, l0*nopersp_val(10,0) + l1*nopersp_val(10,1) + l2*nopersp_val(10,2));
   ok = ok && near4(n11, l0*nopersp_val(11,0) + l1*nopersp_val(11,1) + l2*nopersp_val(11,2));
   ok = ok && near4(n12, l0*nopersp_val(12,0) + l1*nopersp_val(12,1) + l2*nopersp_val(12,2));
   ok = ok && near4(n13, l0*nopersp_val(13,0) + l1*nopersp_val(13,1) + l2*nopersp_val(13,2));
   ok = ok && near4(n14, l0*nopersp_val(14,0) + l1*nopersp_val(14,1) + l2*nopersp_val(14,2));

   colour = ok ? vec4(1.0, 0.0, 0.0, 1.0) : vec4(0.0, 0.0, 1.0, 1.0);
}
