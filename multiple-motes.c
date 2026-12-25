
#include "contiki.h"
#include <stdio.h>

PROCESS(mote_process, "Multiple Sky Motes");
AUTOSTART_PROCESSES(&mote_process);

PROCESS_THREAD(mote_process, ev, data)
{
    static struct etimer timer;
    static int count = 0;

    PROCESS_BEGIN();

    printf("Sky Mote Started!\n");

    etimer_set(&timer, CLOCK_SECOND * 5);

    while(1)
    {
        PROCESS_WAIT_EVENT_UNTIL(etimer_expired(&timer));

        count++;

        printf("Hello from Sky Mote! Message Number: %d\n",
               count);

        etimer_reset(&timer);
    }

    PROCESS_END();
}
