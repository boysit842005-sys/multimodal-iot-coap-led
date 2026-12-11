#!/bin/sh
# Build the actuator node and the border router with the SAME network stack.
# Run on the Ubuntu VM, from this folder inside the Contiki tree
# (e.g. ~/contiki/examples/multimodal-led):
#   ./build.sh nullrdc                       # nullmac + always-on radio
#   ./build.sh contikimac 8                  # nullmac + ContikiMAC, 8 Hz
#   MAC=csma_driver ./build.sh nullrdc       # CSMA: does NOT fit a Sky mote's
#                                            # 48 KB flash with 6LoWPAN fragmentation
# Output: build/<config>/node.sky, build/<config>/border-router.sky and
# build-info.txt. build/current points to the last successful build; the
# Cooja file multimodal-v3.csc loads its firmware from build/current.
set -e

ARGS="$*"
HERE=$(cd "$(dirname "$0")" && pwd)
CONTIKI=$(cd "${CONTIKI:-$HERE/../..}" && pwd)
MAC=${MAC:-nullmac_driver}

case "${1:-nullrdc}" in
  nullrdc)    RDC=nullrdc_driver;    RATE=8;          TAG=nullrdc ;;
  contikimac) RDC=contikimac_driver; RATE=${2:-8};    TAG=contikimac$RATE ;;
  *) echo "usage: [MAC=nullmac_driver] $0 nullrdc | contikimac [2|4|8|16]" >&2; exit 2 ;;
esac
case "$RATE" in 2|4|8|16) ;; *) echo "check rate must be 2, 4, 8 or 16" >&2; exit 2 ;; esac
case "$MAC" in
  csma_driver) TAG=$TAG-csma ;;
  nullmac_driver) TAG=$TAG-nullmac ;;
  *) echo "MAC must be csma_driver or nullmac_driver" >&2; exit 2 ;;
esac

OUT=$HERE/build/$TAG
mkdir -p "$OUT"

fail() {
  echo >&2
  echo "BUILD FAILED: $1" >&2
  echo "If the log says \"region \`rom' overflowed\", the firmware does not fit the" >&2
  echo "48 KB flash of a Sky mote (CSMA costs ~2 KB). Build without it:" >&2
  echo "  MAC=nullmac_driver $0 $ARGS" >&2
  exit 1
}

# Changing -D flags does not trigger a rebuild in Contiki, so always clean.
echo "== node: $MAC + $RDC @ $RATE Hz"
make -C "$HERE" TARGET=sky CONTIKI="$CONTIKI" clean >/dev/null
make -C "$HERE" TARGET=sky CONTIKI="$CONTIKI" RDC=$RDC MAC=$MAC CHECK_RATE=$RATE \
  er-example-server.sky || fail "node"
cp "$HERE/er-example-server.sky" "$OUT/node.sky"

echo "== border router (Contiki examples/ipv6/rpl-border-router)"
BR=$CONTIKI/examples/ipv6/rpl-border-router
make -C "$BR" TARGET=sky clean >/dev/null
make -C "$BR" TARGET=sky \
  DEFINES=NETSTACK_CONF_RDC=$RDC,NETSTACK_CONF_MAC=$MAC,NETSTACK_CONF_RDC_CHANNEL_CHECK_RATE=$RATE,RF_CHANNEL=26,IEEE802154_CONF_PANID=0xABCD \
  border-router.sky || fail "border router"
cp "$BR/border-router.sky" "$OUT/border-router.sky"

printf 'MAC=%s\nRDC=%s\nCHECK_RATE=%s\nCONTIKI=%s\nCONTIKI_COMMIT=%s\n' \
  "$MAC" "$RDC" "$RATE" "$CONTIKI" \
  "$(git -C "$CONTIKI" rev-parse HEAD 2>/dev/null || echo unknown)" > "$OUT/build-info.txt"
ln -sfn "$TAG" "$HERE/build/current"

echo
echo "== built $OUT  (build/current -> $TAG)"
for f in node border-router; do
  drivers=$(msp430-nm "$OUT/$f.sky" 2>/dev/null \
            | grep -oE '(nullrdc|contikimac|cxmac|csma|nullmac)_driver' | sort -u | tr '\n' ' ')
  echo "$f: $drivers"
done
echo "Sky limits: flash text+data <= 49152 B, RAM data+bss <= 10240 B (keep ~1 KB for the stack)"
msp430-size "$OUT/node.sky" "$OUT/border-router.sky"
