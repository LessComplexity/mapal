#include "tree_sitter/parser.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum TokenType {
  GUARD_OPEN,
};

static bool match_str(TSLexer *lexer, const char *s) {
  for (; *s != '\0'; s++) {
    if (lexer->eof(lexer) || lexer->lookahead != (int32_t)(unsigned char)*s) {
      return false;
    }
    lexer->advance(lexer, false);
  }
  return true;
}

static bool match_arrow(TSLexer *lexer) {
  return match_str(lexer, "->");
}

void *tree_sitter_mapal_external_scanner_create(void) { return NULL; }

void tree_sitter_mapal_external_scanner_destroy(void *payload) {
  (void)payload;
}

unsigned tree_sitter_mapal_external_scanner_serialize(void *payload,
                                                      char *buffer) {
  (void)payload;
  (void)buffer;
  return 0;
}

void tree_sitter_mapal_external_scanner_deserialize(void *payload,
                                                    const char *buffer,
                                                    unsigned length) {
  (void)payload;
  (void)buffer;
  (void)length;
}

bool tree_sitter_mapal_external_scanner_scan(void *payload, TSLexer *lexer,
                                             const bool *valid_symbols) {
  (void)payload;
  if (!valid_symbols[GUARD_OPEN]) {
    return false;
  }

  while (!lexer->eof(lexer) &&
         (lexer->lookahead == ' ' || lexer->lookahead == '\t' ||
          lexer->lookahead == '\r' || lexer->lookahead == '\n')) {
    lexer->advance(lexer, true);
  }

  if (lexer->eof(lexer) || lexer->lookahead != '-') {
    return false;
  }

  // Consume only the leading `-` as the GUARD_OPEN token, then look ahead to
  // verify this is a complete single-lexeme guard arrow (`-true->`, `-false->`,
  // `-_->`, `-<digits>->`, or `-"..."->`).
  lexer->advance(lexer, false);
  lexer->mark_end(lexer);

  if (lexer->eof(lexer)) {
    return false;
  }

  int32_t c = lexer->lookahead;
  bool ok = false;

  if (c == 't') {
    ok = match_str(lexer, "true") && match_arrow(lexer);
  } else if (c == 'f') {
    ok = match_str(lexer, "false") && match_arrow(lexer);
  } else if (c == '_') {
    lexer->advance(lexer, false);
    ok = match_arrow(lexer);
  } else if (c >= '0' && c <= '9') {
    while (!lexer->eof(lexer) && lexer->lookahead >= '0' &&
           lexer->lookahead <= '9') {
      lexer->advance(lexer, false);
    }
    ok = match_arrow(lexer);
  } else if (c == '"') {
    lexer->advance(lexer, false);
    while (!lexer->eof(lexer)) {
      if (lexer->lookahead == '\\') {
        lexer->advance(lexer, false);
        if (lexer->eof(lexer) || lexer->lookahead == '\n') {
          return false;
        }
        lexer->advance(lexer, false);
      } else if (lexer->lookahead == '"') {
        lexer->advance(lexer, false);
        ok = match_arrow(lexer);
        break;
      } else if (lexer->lookahead == '\n') {
        return false;
      } else {
        lexer->advance(lexer, false);
      }
    }
  }

  if (ok) {
    lexer->result_symbol = GUARD_OPEN;
    return true;
  }
  return false;
}
