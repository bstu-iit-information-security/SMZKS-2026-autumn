FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gnupg lsb-release apt-transport-https \
        nginx rsyslog nano \
    && curl -fsSL https://packages.wazuh.com/key/GPG-KEY-WAZUH \
        | gpg --dearmor -o /usr/share/keyrings/wazuh.gpg \
    && chmod 644 /usr/share/keyrings/wazuh.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/wazuh.gpg] https://packages.wazuh.com/4.x/apt/ stable main" > /etc/apt/sources.list.d/wazuh.list \
    && apt-get update \
    && WAZUH_MANAGER="wazuh.manager" apt-get install -y wazuh-agent=4.7.3-1 \
    && rm -rf /var/lib/apt/lists/*

RUN for logfile in /var/log/nginx/access.log /var/log/auth.log; do \
        if ! grep -Fq "<location>$logfile</location>" /var/ossec/etc/ossec.conf; then \
            sed -i "0,/<ossec_config>/s|<ossec_config>|<ossec_config>\n  <localfile>\n    <log_format>syslog</log_format>\n    <location>$logfile</location>\n  </localfile>|" /var/ossec/etc/ossec.conf; \
        fi; \
    done && install -o syslog -g adm -m 0640 /dev/null /var/log/auth.log

RUN sed -i -z 's@<log_format>[^<]*</log_format>\([[:space:]]*<location>/var/log/nginx/access\.log</location>\)@<log_format>syslog</log_format>\1@g' /var/ossec/etc/ossec.conf

RUN printf '%s\n' \
        '#!/bin/bash' \
        'rsyslogd' \
        'service nginx start' \
        'service wazuh-agent start' \
        'exec tail -F /var/log/nginx/access.log' \
        > /start.sh && chmod +x /start.sh

EXPOSE 80

CMD ["/start.sh"]
