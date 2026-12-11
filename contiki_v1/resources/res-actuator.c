/* /actuator protocol v3: PUT "seq,command_id,ON" or "seq,command_id,OFF".
 *
 *  seq        decimal 0..4294967295, assigned per device by the host and
 *             increasing. Compared with serial-number arithmetic (RFC 1982),
 *             so wrap-around is handled.
 *  command_id 1..40 ASCII letters, digits, '_' or '-'.
 *
 * Replies (payload "command_id,STATE", STATE = actual LED state):
 *  2.04  applied, or a repeat of a recent command (same id/seq/action;
 *        not applied again)
 *  4.12  stale: seq is not newer than the last applied seq; NOT applied
 *  4.00  "ID conflict": a recent id reused with another seq or action
 *  4.00  "Use seq,id,ON or seq,id,OFF": malformed payload
 * GET returns "ON" or "OFF".
 *
 * The id cache and the last seq are volatile: after a reboot the first
 * command is accepted whatever its seq.
 */
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "contiki.h"
#include "rest-engine.h"
#include "dev/leds.h"

#define ID_MAX 40
#define SEQ_DIGITS_MAX 10
#define CACHE_SIZE 4
/* 4.12 Precondition Failed; Erbium's REST.status table has no name for it. */
#define STATUS_STALE ((4 << 5) | 12)

static char ids[CACHE_SIZE][ID_MAX + 1];
static unsigned char actions[CACHE_SIZE];
static uint32_t seqs[CACHE_SIZE];
static unsigned char next_slot;
static uint32_t last_seq;
static unsigned char have_seq;
static char reply_payload[ID_MAX + 5];

static void actuator_get_handler(void *, void *, uint8_t *, uint16_t, int32_t *);
static void actuator_put_handler(void *, void *, uint8_t *, uint16_t, int32_t *);
RESOURCE(res_actuator, "title=\"LED seq v3\";rt=\"Actuator\"",
         actuator_get_handler, NULL, actuator_put_handler, NULL);

static const char *current_state(void)
{
  return (leds_get() & LEDS_RED) ? "ON" : "OFF";
}

static void send_text(void *response, const char *value)
{
  REST.set_header_content_type(response, REST.type.TEXT_PLAIN);
  REST.set_header_max_age(response, 0);
  REST.set_response_payload(response, value, strlen(value));
}

/* Reply "id,STATE" with the given CoAP status code. */
static void send_state(void *response, unsigned int status, const char *id, int n)
{
  memcpy(reply_payload, id, n);
  reply_payload[n] = ',';
  strcpy(reply_payload + n + 1, current_state());
  REST.set_response_status(response, status);
  send_text(response, reply_payload);
}

/* RFC 1982: a is newer than b. */
static int seq_newer(uint32_t a, uint32_t b)
{
  return (int32_t)(a - b) > 0;
}

static void actuator_get_handler(void *request, void *response,
                                 uint8_t *buffer, uint16_t preferred_size,
                                 int32_t *offset)
{
  (void)request; (void)buffer; (void)preferred_size; (void)offset;
  send_text(response, current_state());
}

static void actuator_put_handler(void *request, void *response,
                                 uint8_t *buffer, uint16_t preferred_size,
                                 int32_t *offset)
{
  const uint8_t *payload;
  const uint8_t *tail;
  char id[ID_MAX + 1];
  uint32_t seq;
  int length, p, start, n, rest, i, slot;
  unsigned char action;
  (void)buffer; (void)offset;

  length = REST.get_request_payload(request, &payload);
  /* Shortest valid payload: "0,a,ON". */
  if(payload == NULL || length < 6 || length > SEQ_DIGITS_MAX + ID_MAX + 5) {
    goto invalid;
  }

  /* seq: 1..10 decimal digits, must fit in 32 bits. */
  seq = 0;
  for(p = 0; p < length && payload[p] != ','; ++p) {
    unsigned char c = payload[p];
    uint32_t digit;
    if(p >= SEQ_DIGITS_MAX || c < '0' || c > '9') { goto invalid; }
    digit = (uint32_t)(c - '0');
    if(seq > (0xFFFFFFFFUL - digit) / 10) { goto invalid; }
    seq = seq * 10 + digit;
  }
  if(p == 0 || p >= length) { goto invalid; }

  /* command_id */
  start = p + 1;
  for(n = 0; start + n < length && payload[start + n] != ','; ++n) {
    unsigned char c = payload[start + n];
    if(n >= ID_MAX || !((c >= 'a' && c <= 'z') ||
       (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
       c == '_' || c == '-')) {
      goto invalid;
    }
    id[n] = (char)c;
  }
  if(n == 0 || start + n >= length) { goto invalid; }
  id[n] = 0;

  /* action; rest counts the comma before it. */
  rest = length - (start + n);
  tail = payload + start + n + 1;
  if(rest == 3 && memcmp(tail, "ON", 2) == 0) {
    action = 1;
  } else if(rest == 4 && memcmp(tail, "OFF", 3) == 0) {
    action = 0;
  } else { goto invalid; }

  /* Reserve enough room for "id,OFF" before actuation. */
  if(preferred_size < (uint16_t)(n + 4)) { goto invalid; }

  /* 1. Repeat of a recent command (e.g. CoAP retransmission after a lost
   *    ACK): report the state, never apply it a second time. */
  slot = -1;
  for(i = 0; i < CACHE_SIZE; ++i) {
    if(strcmp(ids[i], id) == 0) { slot = i; break; }
  }
  if(slot >= 0) {
    if(actions[slot] != action || seqs[slot] != seq) {
      REST.set_response_status(response, REST.status.BAD_REQUEST);
      send_text(response, "ID conflict");
      printf("[ACTUATOR] seq=%lu id=%s result=conflict\n", (unsigned long)seq, id);
      return;
    }
    send_state(response, REST.status.CHANGED, id, n);
    printf("[ACTUATOR] seq=%lu id=%s result=dup state=%s\n",
           (unsigned long)seq, id, current_state());
    return;
  }

  /* 2. Older than (or equal to) the last applied command: it arrived late,
   *    e.g. overtaken by a newer command while being retransmitted. */
  if(have_seq && !seq_newer(seq, last_seq)) {
    send_state(response, STATUS_STALE, id, n);
    printf("[ACTUATOR] seq=%lu id=%s result=stale last=%lu state=%s\n",
           (unsigned long)seq, id, (unsigned long)last_seq, current_state());
    return;
  }

  /* 3. Newer: apply. */
  if(action) { leds_on(LEDS_RED); } else { leds_off(LEDS_RED); }
  last_seq = seq;
  have_seq = 1;
  strcpy(ids[next_slot], id);
  actions[next_slot] = action;
  seqs[next_slot] = seq;
  next_slot = (next_slot + 1) % CACHE_SIZE;
  send_state(response, REST.status.CHANGED, id, n);
  printf("[ACTUATOR] seq=%lu id=%s result=applied state=%s\n",
         (unsigned long)seq, id, current_state());
  return;

invalid:
  REST.set_response_status(response, REST.status.BAD_REQUEST);
  send_text(response, "Use seq,id,ON or seq,id,OFF");
}
