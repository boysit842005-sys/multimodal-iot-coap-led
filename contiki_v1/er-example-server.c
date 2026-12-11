/* CoAP server for one LED actuator node. Registers only /actuator
 * (resources/res-actuator.c); the Makefile compiles every file in resources/.
 */
#include <stdio.h>
#include "contiki.h"
#include "contiki-net.h"
#include "rest-engine.h"

extern resource_t res_actuator;

PROCESS(er_example_server, "LED actuator CoAP server");
AUTOSTART_PROCESSES(&er_example_server);

PROCESS_THREAD(er_example_server, ev, data)
{
  PROCESS_BEGIN();

  PROCESS_PAUSE();
  printf("[BOOT] /actuator protocol v3 (seq,id,ON|OFF)\n");

  rest_init_engine();
  rest_activate_resource(&res_actuator, "actuator");

  while(1) {
    PROCESS_WAIT_EVENT();
  }

  PROCESS_END();
}
