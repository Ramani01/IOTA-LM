import sys

class UTF8ValidatorFSM:
    """UTF-8 Finite State Machine validator and probability mask generator."""
    
    # Precomputed masks for states 0..8
    _MASKS = {}
    
    @classmethod
    def get_mask(cls, state: int, allow_control: bool = False):
        key = (state, allow_control)
        if key in cls._MASKS:
            return cls._MASKS[key]
        
        mask = [False] * 256
        if state == 0:
            for b in range(0x80):
                if allow_control or (b in (9, 10) or 0x20 <= b <= 0x7E):
                    mask[b] = True
            for b in range(0xC2, 0xE0):
                mask[b] = True
            for b in range(0xE0, 0xF5):
                mask[b] = True
        elif state == 1:
            for b in range(0x80, 0xC0):
                mask[b] = True
        elif state == 2:  # E0
            for b in range(0xA0, 0xC0):
                mask[b] = True
        elif state == 3:  # E1..EC, EE..EF
            for b in range(0x80, 0xC0):
                mask[b] = True
        elif state == 4:  # ED
            for b in range(0x80, 0xA0):
                mask[b] = True
        elif state == 5:  # F0
            for b in range(0x90, 0xC0):
                mask[b] = True
        elif state == 6:  # F1..F3
            for b in range(0x80, 0xC0):
                mask[b] = True
        elif state == 7:  # F4
            for b in range(0x80, 0x90):
                mask[b] = True
        elif state == 8:  # 2nd cont for 4-byte
            for b in range(0x80, 0xC0):
                mask[b] = True
                
        cls._MASKS[key] = mask
        return mask

    @classmethod
    def next_state(cls, state: int, byte: int) -> int:
        if state == 0:
            if byte < 0x80:
                return 0
            elif 0xC2 <= byte <= 0xDF:
                return 1
            elif byte == 0xE0:
                return 2
            elif (0xE1 <= byte <= 0xEC) or (0xEE <= byte <= 0xEF):
                return 3
            elif byte == 0xED:
                return 4
            elif byte == 0xF0:
                return 5
            elif 0xF1 <= byte <= 0xF3:
                return 6
            elif byte == 0xF4:
                return 7
            else:
                return 0  # Invalid
        elif state in (1,):
            return 0
        elif state in (2, 3, 4):
            return 1
        elif state in (5, 6, 7):
            return 8
        elif state == 8:
            return 1
        return 0

# Test on various strings: English, Spanish, Greek, Chinese, Emoji
test_strings = ["Hello World!", "café", "αβγδε", "你好世界", "🤖🚀🔥"]
for s in test_strings:
    b_seq = s.encode("utf-8")
    st = 0
    for b in b_seq:
        mask = UTF8ValidatorFSM.get_mask(st, allow_control=True)
        assert mask[b], f"Byte {hex(b)} was rejected in state {st} for {s}"
        st = UTF8ValidatorFSM.next_state(st, b)
    assert st == 0, f"Ended in non-zero state {st} for {s}"
print("All UTF-8 test sequences passed FSM validation successfully!")

