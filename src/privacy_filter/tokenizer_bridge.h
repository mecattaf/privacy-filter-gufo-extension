// SPDX-License-Identifier: Apache-2.0
// C ABI of tokenizer-rs (see src/lib.rs).
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
typedef struct PfTokenizer PfTokenizer;
typedef struct {
  uint8_t* data;
  size_t len;
  size_t capacity;
} PfBytes;
typedef struct {
  int32_t* data;
  size_t len;
  size_t capacity;
} PfIds;
PfTokenizer* pf_tokenizer_open(const uint8_t*, size_t, PfBytes*);
void pf_tokenizer_close(PfTokenizer*);
void pf_bytes_free(PfBytes);
void pf_ids_free(PfIds);
int pf_tokenizer_encode(const PfTokenizer*, const uint8_t*, size_t, PfIds*,
                        PfBytes*);
uint32_t pf_tokenizer_vocab_size(const PfTokenizer*);
int pf_tokenizer_piece(const PfTokenizer*, uint32_t, PfBytes*, PfBytes*);
#ifdef __cplusplus
}
#endif
