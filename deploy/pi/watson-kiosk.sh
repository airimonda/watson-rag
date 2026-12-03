#!/bin/bash
# Pi desktop autostart (labwc): show Watson's screen full screen on the monitor.
# Install: copy to ~/watson-kiosk.sh, chmod +x, and add the line
#   /home/abnunez/watson-kiosk.sh &
# to ~/.config/labwc/autostart.  The server itself is the systemd user service watson-pilot
# (enabled, with linger), so it starts at boot with or without a monitor.
# No monitor connected (headless Pi): do nothing, so Chromium does not hold ~300 MB of RAM.
URL=${WATSON_URL:-http://localhost:8301/}
LOG=$HOME/watson-kiosk.log

connected() { grep -qx connected /sys/class/drm/card*-HDMI-A-*/status 2>/dev/null; }

for i in $(seq 1 30); do connected && break; sleep 2; done      # a monitor may wake up late
if ! connected; then echo "$(date) no monitor: kiosk not started" >> "$LOG"; exit 0; fi
for i in $(seq 1 90); do curl -s -o /dev/null "$URL" && break; sleep 2; done   # wait for watson-pilot
echo "$(date) starting kiosk on $URL" >> "$LOG"
exec chromium --kiosk --noerrdialogs --disable-infobars --no-first-run --password-store=basic \
  --autoplay-policy=no-user-gesture-required --check-for-update-interval=31536000 "$URL" >> "$LOG" 2>&1
