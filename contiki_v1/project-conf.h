/*
 * Based on the Erbium (Er) example project configuration,
 * Copyright (c) 2013, Institute for Pervasive Computing, ETH Zurich.
 * All rights reserved. (BSD 3-clause, see the Contiki source tree.)
 */

#ifndef PROJECT_CONF_H_
#define PROJECT_CONF_H_

/* Radio: must match the border router. */
#undef RF_CHANNEL
#define RF_CHANNEL                     26
#undef IEEE802154_CONF_PANID
#define IEEE802154_CONF_PANID          0xABCD

#define PLATFORM_HAS_LEDS 1

/* Network stack under test. Set from the Makefile (RDC=, MAC=, CHECK_RATE=);
 * the border router must be built with the same values (see build.sh).
 *  - MAC nullmac_driver (default): no MAC queue/backoff/retransmission; a lost
 *    frame is recovered only by CoAP. csma_driver adds CCA backoff and
 *    retransmissions but does not fit a Sky node together with 6LoWPAN
 *    fragmentation, and without link-layer ACKs (nullrdc on Sky requests none)
 *    it cannot detect losses anyway.
 *  - RDC nullrdc_driver (radio always on) or contikimac_driver (duty cycled). */
#ifndef PROJECT_RDC
#define PROJECT_RDC                    nullrdc_driver
#endif
#ifndef PROJECT_MAC
#define PROJECT_MAC                    nullmac_driver
#endif
#ifndef PROJECT_CHECK_RATE
#define PROJECT_CHECK_RATE             8
#endif
#undef NETSTACK_CONF_RDC
#define NETSTACK_CONF_RDC              PROJECT_RDC
#undef NETSTACK_CONF_MAC
#define NETSTACK_CONF_MAC              PROJECT_MAC
#undef NETSTACK_CONF_RDC_CHANNEL_CHECK_RATE
#define NETSTACK_CONF_RDC_CHANNEL_CHECK_RATE PROJECT_CHECK_RATE

/* No TCP on CoAP nodes. */
#undef UIP_CONF_TCP
#define UIP_CONF_TCP                   0

/* Largest reply is "id,OFF" (<= 44 bytes). */
#undef REST_MAX_CHUNK_SIZE
#define REST_MAX_CHUNK_SIZE            64

/* Each open transaction holds one CoAP packet buffer. The node only answers
 * with piggybacked ACKs, so 2 is enough and leaves RAM for the CSMA queue. */
#undef COAP_MAX_OPEN_TRANSACTIONS
#define COAP_MAX_OPEN_TRANSACTIONS     2

#undef COAP_LINK_FORMAT_FILTERING
#define COAP_LINK_FORMAT_FILTERING     0
#undef COAP_PROXY_OPTION_PROCESSING
#define COAP_PROXY_OPTION_PROCESSING   0

/* Flash budget (Sky: 48 KB). CSMA + RPL + CoAP + 6LoWPAN fragmentation does
 * not fit; build with MAC=nullmac_driver (build.sh). Fragmentation must stay
 * ON: this Contiki tree has no 6LoWPAN context for aaaa::/64, so global
 * addresses travel uncompressed (16 bytes each) and a CoAP PUT or a default
 * ping (~112-120 bytes of IPv6) is split into 2 radio frames. Measured in
 * Cooja: with fragmentation off the node silently dropped every ping.
 * Features this node does not use:
 *  - Energest: radio-on time is measured by Cooja's PowerTracker instead.
 *  - Process name strings and extra IPv6 input sanity checks. */
#undef ENERGEST_CONF_ON
#define ENERGEST_CONF_ON               0
#undef PROCESS_CONF_NO_PROCESS_NAMES
#define PROCESS_CONF_NO_PROCESS_NAMES  1
#undef UIP_CONF_IPV6_CHECKS
#define UIP_CONF_IPV6_CHECKS           0

#endif /* PROJECT_CONF_H_ */
