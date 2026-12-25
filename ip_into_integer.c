#include "contiki.h"
#include "net/ipv6/uip.h"
#include "net/ipv6/uip-ds6.h"
#include <stdio.h>

PROCESS(ip_process, "IP to Integer");
AUTOSTART_PROCESSES(&ip_process);

PROCESS_THREAD(ip_process, ev, data)
{
    uip_ipaddr_t ipaddr;

    PROCESS_BEGIN();

    if(uip_ds6_get_global(ADDR_PREFERRED, &ipaddr) != NULL) {
        uint32_t value =
            ((uint32_t)ipaddr.u8[12] << 24) |
            ((uint32_t)ipaddr.u8[13] << 16) |
            ((uint32_t)ipaddr.u8[14] << 8) |
            (uint32_t)ipaddr.u8[15];

        printf("IPv6 last 32-bit integer: %lu\n",
               (unsigned long)value);
    }

    PROCESS_END();
}