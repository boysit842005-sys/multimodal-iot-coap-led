CONTIKI_PROJECT = er-example-server
all: $(CONTIKI_PROJECT)

# Path to the Contiki tree; override on the command line:
#   make TARGET=sky CONTIKI=~/contiki
CONTIKI ?= ../..

# Network stack under test (must match the border router; use build.sh to
# build both together):
#   make TARGET=sky RDC=contikimac_driver CHECK_RATE=8
RDC ?= nullrdc_driver
# nullmac: CSMA + 6LoWPAN fragmentation does not fit the Sky's 48 KB flash.
MAC ?= nullmac_driver
CHECK_RATE ?= 8
CFLAGS += -DPROJECT_RDC=$(RDC) -DPROJECT_MAC=$(MAC) -DPROJECT_CHECK_RATE=$(CHECK_RATE)

CFLAGS += -DPROJECT_CONF_H=\"project-conf.h\"

# Build every CoAP resource in ./resources
REST_RESOURCES_DIR = ./resources
REST_RESOURCES_FILES = $(notdir $(shell find $(REST_RESOURCES_DIR) -name '*.c'))
PROJECTDIRS += $(REST_RESOURCES_DIR)
PROJECT_SOURCEFILES += $(REST_RESOURCES_FILES)

# Linker optimizations
SMALL = 1

# REST engine on top of the Erbium CoAP implementation
APPS += er-coap
APPS += rest-engine

CONTIKI_WITH_IPV6 = 1
include $(CONTIKI)/Makefile.include

# Border router helpers (tunslip6 from the Contiki tree)
$(CONTIKI)/tools/tunslip6: $(CONTIKI)/tools/tunslip6.c
	(cd $(CONTIKI)/tools && $(MAKE) tunslip6)

connect-router: $(CONTIKI)/tools/tunslip6
	sudo $(CONTIKI)/tools/tunslip6 aaaa::1/64

connect-router-cooja: $(CONTIKI)/tools/tunslip6
	sudo $(CONTIKI)/tools/tunslip6 -a 127.0.0.1 -p 60001 aaaa::1/64
