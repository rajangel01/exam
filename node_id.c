
#include "contiki.h"
#include "sys/node-id.h"
#include "net/linkaddr.h"
#include <stdio.h>

PROCESS(node_id_process, "Node ID Example");
AUTOSTART_PROCESSES(&node_id_process);

PROCESS_THREAD(node_id_process, ev, data)
{
    static struct etimer timer;

    PROCESS_BEGIN();

    printf("My Node ID: %u\n", node_id);

    printf("My Link Address: %u.%u\n",
           linkaddr_node_addr.u8[0],
           linkaddr_node_addr.u8[1]);

    etimer_set(&timer, CLOCK_SECOND * 5);

    while(1) {
        PROCESS_WAIT_EVENT_UNTIL(etimer_expired(&timer));

        printf("Node ID: %u is running\n", node_id);

        etimer_reset(&timer);
    }

    PROCESS_END();
}
