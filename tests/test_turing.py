"""Tests for the minimal Turing-complete interpreter."""

import pytest
from esi.turing import (
    run,
    encode_prefix_free,
    decode_prefix_free,
    prefix_free_length,
    enumerate_programs,
)


class TestPrefixFreeEncoding:
    def test_encode_empty(self):
        assert encode_prefix_free("") == "0"

    def test_encode_one_bit(self):
        assert encode_prefix_free("0") == "100"
        assert encode_prefix_free("1") == "101"

    def test_encode_decode_roundtrip(self):
        for body in ["", "0", "1", "0110", "11001100"]:
            encoded = encode_prefix_free(body)
            result = decode_prefix_free(encoded)
            assert result is not None
            decoded_body, remainder = result
            assert decoded_body == body
            assert remainder == ""

    def test_prefix_free_property(self):
        # No encoded program is a prefix of another
        bodies = ["", "0", "1", "00", "01", "10", "11"]
        encoded = [encode_prefix_free(b) for b in bodies]
        for i, a in enumerate(encoded):
            for j, b in enumerate(encoded):
                if i != j:
                    assert not b.startswith(a), (
                        f"'{a}' (from '{bodies[i]}') is prefix of "
                        f"'{b}' (from '{bodies[j]}')"
                    )

    def test_prefix_free_length(self):
        assert prefix_free_length(0) == 1
        assert prefix_free_length(4) == 9
        assert prefix_free_length(8) == 17


class TestExecution:
    def test_empty_program_halts(self):
        result = run("", max_steps=100)
        assert result.halted
        assert result.output == ""

    def test_write_zero(self):
        # Opcode 00, operand 00 -> WRITE 0
        result = run("0000", max_steps=100)
        assert result.output == "0"
        assert result.halted

    def test_write_one(self):
        # Opcode 00, operand 01 -> WRITE 1
        result = run("0001", max_steps=100)
        assert result.output == "1"
        assert result.halted

    def test_multiple_writes(self):
        # Two WRITE instructions: WRITE 0, WRITE 1
        result = run("00000001", max_steps=100)
        assert result.output == "01"
        assert result.halted

    def test_move_does_not_produce_output(self):
        # MOVE right: opcode 01, operand 01
        result = run("0101", max_steps=100)
        assert result.output == ""
        assert result.halted

    def test_flip_and_jump_loop(self):
        # FLIP (10 00), WRITE 0 (00 00), JUMP back 1 (11 01)
        # Step 1: FLIP -> tape[0]=1, pc=1
        # Step 2: WRITE 0 -> output="0", pc=2
        # Step 3: JUMP back 1: tape[0]==1, pc=2-1=1
        # Step 4: WRITE 0 -> output="00", pc=2
        # ... infinite loop producing "000..."
        program = "100000001101"
        result = run(program, max_steps=50)
        assert not result.halted
        assert "0" in result.output
        assert len(result.output) > 1

    def test_step_limit(self):
        # An infinite loop should be caught
        # FLIP (10 00), JUMP 0 (11 00) — flip tape then jump to self
        # tape goes 0->1, jump back 0 (to self at index 1), then
        # tape is 1 so jump back 0 (stay at 1), infinite loop
        program = "10001100"
        result = run(program, max_steps=100)
        assert not result.halted
        assert result.steps_used == 100


class TestEnumeration:
    def test_includes_empty(self):
        programs = enumerate_programs(0)
        assert "" in programs

    def test_count_length_4(self):
        programs = enumerate_programs(4)
        # Empty + all 4-bit strings = 1 + 16 = 17
        assert len(programs) == 17

    def test_count_length_8(self):
        programs = enumerate_programs(8)
        # Empty + 16 (4-bit) + 256 (8-bit) = 273
        assert len(programs) == 273

    def test_all_unique(self):
        programs = enumerate_programs(8)
        assert len(programs) == len(set(programs))
