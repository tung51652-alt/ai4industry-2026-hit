"""Solve the pilot's numeric questions from their stated parameters and source rules."""

from fractions import Fraction


def solve(spec):
    op, p = spec["operation"], spec["parameters"]
    if op == "product":
        return [f"{p['f_kHz'] * p['bits_per_tick']} kbit/s"]
    if op == "propagation_ratio":
        ratio = Fraction(p["length_y"], p["length_x"])
        return [f"Trễ lan truyền của Y gấp { {3: 'ba'}[ratio] } X"]
    if op == "tdma_remainder":
        value = Fraction(p["cycle_ms"]) - p["slots"] * Fraction(p["slot_ms"])
        assert 100 * value == int(100 * value)
        integer, cents = divmod(int(100 * value), 100)
        return [f"{integer},{cents:02d} ms"]
    if op == "crc_length":
        return [f"{p['message_bits'] + max(p['polynomial_powers'])} bit"]
    if op == "hdlc_time":
        bits = sum(p["field_bits"]) + 8 * p["data_bytes"]
        answer = Fraction(bits * 1000, p["rate_bit_per_s"])
        return [f"{float(answer):.2f} ms".replace(".", ",")]
    if op == "nyquist_inverse":
        return [f"{Fraction(p['rate_kbit_s'], 2 * (p['levels'].bit_length() - 1))} kHz"]
    if op == "capacity":
        nyquist = 2 * p["bandwidth_kHz"] * (p["levels"].bit_length() - 1)
        shannon = p["bandwidth_kHz"] * p["snr_linear"].bit_length()
        return [f"{min(nyquist, shannon)} kbit/s"]
    if op == "can_tail":
        return [f"{sum(p['field_bits'])} bit"]
    if op == "can_arbitration":
        winner = min(p["frames"], key=lambda frame: int(frame["id_hex"], 16))
        return [f"{winner['payload_bytes'] * 8 + p['ack_bits'] + p['eof_bits']} bit"]
    if op == "modbus_exception":
        return [f"{int(p['request_hex'], 16) | 0x80:02X} hex ở lần 1 và không có đáp ứng ở lần 2"]
    if op == "interbus_serial":
        size = p["payload_bytes"] + sum(p["fixed_fields_bytes"])
        return [f"{size * (8 + p['overhead_bits_per_character'])} bit"]
    if op == "asi_exchange":
        wire = p["call_bits"] + p["reply_bits"]
        info = p["call_useful_bits"] + p["reply_useful_bits"]
        return [f"Tổng cộng truyền {wire} bit", f"Hai trường thông tin cộng lại chiếm {info} bit"]
    if op == "4b5b":
        assert p["payload_bits"] % 4 == 0
        return [f"{p['payload_bits'] // 4 * 5} bit"]
    if op == "project_cost":
        totals = {name: sum(costs) for name, costs in p["costs_million"].items()}
        winner = min(totals, key=totals.get)
        return [f"{winner}, tổng {totals[winner]} triệu đồng"]
    if op == "opc_ratio":
        low = Fraction(p["original_per_s"], p["slowdown_high"])
        high = Fraction(p["original_per_s"], p["slowdown_low"])
        return [f"Custom Interfaces, Automation Interface, {low}–{high} lượt/s"]
    if op == "transmission_duration":
        return [f"{Fraction(1000 * p['amount'] * p['bits_per_unit'], p['rate_bit_per_s'])} ms"]
    if op == "prof_table":
        rates = [Fraction(rate) for rate, reach in p["table_rates_and_meters"]
                 if reach >= p["length_m"] and Fraction(rate) < p["daisy_chain_min_kbit_s"]]
        rate = max(rates)
        return [f"{float(rate):g} kbit/s".replace(".", ",")]
    raise ValueError(f"Unknown operation {op!r}")
