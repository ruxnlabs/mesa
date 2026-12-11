/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * A Metal library file around one function's bitcode.
 *
 * The layout was read off libraries that Apple's public compiler built from
 * shaders of ours: a header, a list with one entry for each function, two
 * lists that are empty here, and the bitcode. An entry is a row of tagged
 * fields: the function's name, its kind, the SHA-256 of its bitcode, the
 * bitcode's length, where its part begins in each of the three sections
 * behind the list, and two versions. The first of the two lists has, for a
 * vertex function that reads attributes, their names with their indices and
 * their types. Given the compiler's bitcode this writes the compiler's
 * file, byte for byte.
 */

#include "air_private.h"

#include <stdlib.h>
#include <string.h>

/*
 * SHA-256, FIPS 180-4.
 */

static const uint32_t sha256_k[64] = {
   0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
   0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
   0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
   0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
   0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
   0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
   0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
   0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
   0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
   0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
   0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

static uint32_t
rotr(uint32_t x, unsigned n)
{
   return x >> n | x << (32 - n);
}

static void
sha256_block(uint32_t state[8], const uint8_t block[64])
{
   uint32_t w[64], v[8];

   for (unsigned i = 0; i < 16; i++) {
      w[i] = (uint32_t)block[4 * i] << 24 | (uint32_t)block[4 * i + 1] << 16 |
             (uint32_t)block[4 * i + 2] << 8 | block[4 * i + 3];
   }
   for (unsigned i = 16; i < 64; i++) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ w[i - 15] >> 3;
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ w[i - 2] >> 10;
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
   }
   memcpy(v, state, sizeof(v));
   for (unsigned i = 0; i < 64; i++) {
      uint32_t s1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
      uint32_t choice = (v[4] & v[5]) ^ (~v[4] & v[6]);
      uint32_t t1 = v[7] + s1 + choice + sha256_k[i] + w[i];
      uint32_t s0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
      uint32_t majority = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
      uint32_t t2 = s0 + majority;
      memmove(&v[1], &v[0], 7 * sizeof(v[0]));
      v[4] += t1;
      v[0] = t1 + t2;
   }
   for (unsigned i = 0; i < 8; i++)
      state[i] += v[i];
}

void
air_sha256(const void *data, size_t size, uint8_t digest[32])
{
   uint32_t state[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
   const uint8_t *bytes = data;
   size_t whole = size / 64;
   uint8_t last[128] = {0};

   for (size_t i = 0; i < whole; i++)
      sha256_block(state, bytes + 64 * i);

   size_t rest = size - 64 * whole;
   size_t padded = rest < 56 ? 64 : 128;
   memcpy(last, bytes + 64 * whole, rest);
   last[rest] = 0x80;
   uint64_t bits = (uint64_t)size * 8;
   for (unsigned i = 0; i < 8; i++)
      last[padded - 1 - i] = bits >> (8 * i);
   sha256_block(state, last);
   if (padded == 128)
      sha256_block(state, last + 64);

   for (unsigned i = 0; i < 8; i++) {
      digest[4 * i] = state[i] >> 24;
      digest[4 * i + 1] = state[i] >> 16;
      digest[4 * i + 2] = state[i] >> 8;
      digest[4 * i + 3] = state[i];
   }
}

/*
 * The file. Every number in it is little-endian.
 */

struct bytes {
   uint8_t *data;
   size_t size;
   size_t room;
};

static void
put(struct bytes *out, const void *data, size_t size)
{
   if (out->size + size > out->room) {
      out->room = MAX2(2 * out->room, out->size + size + 256);
      out->data = realloc(out->data, out->room);
   }
   memcpy(out->data + out->size, data, size);
   out->size += size;
}

static void
put_int(struct bytes *out, uint64_t value, unsigned size)
{
   uint8_t raw[8];
   for (unsigned i = 0; i < size; i++)
      raw[i] = value >> (8 * i);
   put(out, raw, size);
}

static void
put_tag(struct bytes *out, const char *name, const void *data, size_t size)
{
   put(out, name, 4);
   put_int(out, size, 2);
   put(out, data, size);
}

/* Bitcode behind LLVM's wrapper header, filled to 16 bytes, as the
 * compiler's is. LLVM writes it so itself for a target of Apple's. */
static void
wrap_bitcode(struct bytes *out, const void *bitcode, size_t size)
{
   static const uint8_t magic[4] = {0xde, 0xc0, 0x17, 0x0b};

   if (size >= 4 && !memcmp(bitcode, magic, 4)) {
      put(out, bitcode, size);
      return;
   }
   put(out, magic, 4);
   put_int(out, 0, 4);
   put_int(out, 20, 4);
   put_int(out, size, 4);
   put_int(out, 0xffffffff, 4);
   put(out, bitcode, size);
   while (out->size % 16)
      put_int(out, 0, 1);
}

void *
air_metallib(const struct air_options *options,
             const struct air_shader_info *info, const void *bitcode,
             size_t bitcode_size, size_t *size)
{
   /* TYPE in a metallib entry, distinct from Metal's MTLFunctionType. */
   uint8_t kind;
   switch (info->stage) {
   case MESA_SHADER_VERTEX:   kind = 0; break;
   case MESA_SHADER_FRAGMENT: kind = 1; break;
   case MESA_SHADER_COMPUTE:
   case MESA_SHADER_KERNEL:   kind = 2; break;
   case MESA_SHADER_TASK:     kind = 8; break;
   case MESA_SHADER_MESH:     kind = 7; break;
   default:
      *size = 0;
      return NULL;
   }

   uint16_t air_major = options->air_version[0] ? options->air_version[0] : 2;
   uint16_t air_minor = options->air_version[0] ? options->air_version[1] : 9;
   uint16_t language_major =
      options->language_version[0] ? options->language_version[0] : 4;
   uint16_t language_minor =
      options->language_version[0] ? options->language_version[1] : 1;
   uint16_t os_major = options->os_version[0] ? options->os_version[0] : 27;
   uint16_t os_minor = options->os_version[0] ? options->os_version[1] : 2;

   struct bytes code = {0}, entry = {0}, out = {0};
   wrap_bitcode(&code, bitcode, bitcode_size);

   uint8_t digest[32];
   air_sha256(code.data, code.size, digest);

   /* The function's entry in the list. */
   struct bytes field = {0};
   put_tag(&entry, "NAME", info->function, strlen(info->function) + 1);
   put_tag(&entry, "TYPE", &kind, 1);
   put_tag(&entry, "HASH", digest, sizeof(digest));
   put_int(&field, code.size, 8);
   put_tag(&entry, "MDSZ", field.data, field.size);
   /* Where this function's part begins in each of the three sections
    * behind the list. */
   field.size = 0;
   put_int(&field, 0, 8);
   put_int(&field, 0, 8);
   put_int(&field, 0, 8);
   put_tag(&entry, "OFFT", field.data, field.size);
   field.size = 0;
   put_int(&field, air_major, 2);
   put_int(&field, air_minor, 2);
   put_int(&field, language_major, 2);
   put_int(&field, language_minor, 2);
   put_tag(&entry, "VERS", field.data, field.size);
   put(&entry, "ENDT", 4);
   free(field.data);

   /* The second list: nothing, or a vertex function's attributes. VATT has
    * their count and for each its name and its index, with the top bit set
    * on one that the function reads. VATY has their count and a byte for
    * each: its type as Metal's MTLDataType numbers it. */
   struct bytes second = {0};
   if (info->stage == MESA_SHADER_VERTEX && info->num_inputs) {
      struct bytes names = {0}, types = {0};
      put_int(&names, info->num_inputs, 2);
      put_int(&types, info->num_inputs, 2);
      for (unsigned i = 0; i < info->num_inputs; i++) {
         const struct air_io *io = &info->inputs[i];
         put(&names, io->name, strlen(io->name) + 1);
         put_int(&names, io->index | (io->unused ? 0 : 0x8000), 2);
         put_int(&types, io->data_type, 1);
      }
      put_tag(&second, "VATT", names.data, names.size);
      put_tag(&second, "VATY", types.data, types.size);
      free(names.data);
      free(types.data);
   }
   put(&second, "ENDT", 4);

   /* An entry is counted with its own length word. The list's length in
    * the header leaves out the list's count and its end mark. The two
    * other lists are counted without their length word, and in the header
    * with it. */
   const uint64_t entry_size = entry.size + 4;
   const uint64_t second_size = second.size + 4;
   const uint64_t empty_size = 8;
   const uint64_t header_size = 4 + 12 + 8 + 4 * 16;
   const uint64_t list_at = header_size;
   const uint64_t second_at = list_at + 4 + entry_size + 4;
   const uint64_t third_at = second_at + second_size;
   const uint64_t code_at = third_at + empty_size;

   put(&out, "MTLB", 4);
   /* Twelve bytes that were the same in every library the public compiler
    * built for macOS 27.2. The last four read as the system's version; the
    * rest is written as it was seen. */
   static const uint8_t head[8] = {0x01, 0x80, 0x02, 0x00,
                                   0x09, 0x00, 0x00, 0x81};
   put(&out, head, sizeof(head));
   put_int(&out, os_major, 2);
   put_int(&out, os_minor, 2);
   put_int(&out, code_at + code.size, 8);
   put_int(&out, list_at, 8);
   put_int(&out, entry_size, 8);
   put_int(&out, second_at, 8);
   put_int(&out, second_size, 8);
   put_int(&out, third_at, 8);
   put_int(&out, empty_size, 8);
   put_int(&out, code_at, 8);
   put_int(&out, code.size, 8);

   put_int(&out, 1, 4);
   put_int(&out, entry_size, 4);
   put(&out, entry.data, entry.size);
   put(&out, "ENDT", 4);
   put_int(&out, second.size, 4);
   put(&out, second.data, second.size);
   put_int(&out, 4, 4);
   put(&out, "ENDT", 4);
   put(&out, code.data, code.size);

   free(second.data);
   free(entry.data);
   free(code.data);
   *size = out.size;
   return out.data;
}
