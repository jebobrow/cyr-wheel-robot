from machine import UART, Pin
import time

# CRSF constants
CRSF_SYNC = 0xC8
CRSF_FRAMETYPE_RC_CHANNELS = 0x16
CRSF_BAUDRATE = 420000
NUM_CHANNELS = 16

uart = UART(0, baudrate=CRSF_BAUDRATE, tx=Pin(0), rx=Pin(1))

buf = bytearray(64)
buf_pos = 0

def crsf_crc8(data):
    """CRC8 with polynomial 0xD5 (CRSF/DVB-S2)."""
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x80:
                crc = (crc << 1) ^ 0xD5
            else:
                crc = crc << 1
            crc &= 0xFF
    return crc

def parse_channels(payload):
    """Parse 16 RC channels from 22 bytes of packed 11-bit data."""
    channels = []
    bit_offset = 0
    for _ in range(NUM_CHANNELS):
        byte_index = bit_offset // 8
        bit_index = bit_offset % 8
        # Grab 3 bytes and extract 11 bits
        val = payload[byte_index] | (payload[byte_index + 1] << 8)
        if byte_index + 2 < len(payload):
            val |= payload[byte_index + 2] << 16
        val = (val >> bit_index) & 0x7FF
        channels.append(val)
        bit_offset += 11
    return channels

def crsf_to_us(value):
    """Convert CRSF 11-bit value (172-1811) to microseconds (988-2012)."""
    return int((value - 172) * (1024 / 1639) + 988)

print("Waiting for CRSF data from ELRS receiver...")

while True:
    if uart.any():
        data = uart.read()
        if data is None:
            continue

        for byte in data:
            buf[buf_pos] = byte
            buf_pos += 1

            # Look for sync byte at position 0
            if buf_pos == 1 and buf[0] != CRSF_SYNC:
                buf_pos = 0
                continue

            # Once we have sync + length, we know the full frame size
            if buf_pos >= 2:
                frame_len = buf[1]
                total_len = frame_len + 2  # sync + len + payload + crc

                if frame_len > 62 or frame_len < 2:
                    buf_pos = 0
                    continue

                if buf_pos >= total_len:
                    frame_type = buf[2]
                    payload = buf[3:total_len - 1]
                    crc_byte = buf[total_len - 1]

                    # CRC is over type + payload
                    calc_crc = crsf_crc8(buf[2:total_len - 1])

                    if crc_byte == calc_crc and frame_type == CRSF_FRAMETYPE_RC_CHANNELS:
                        channels = parse_channels(payload)
                        us_values = [crsf_to_us(ch) for ch in channels]
                        print("CH1-4:", us_values[0:4], "| CH5-8:", us_values[4:8])

                    buf_pos = 0

    time.sleep_ms(1)