"""
Minimal Turing-complete program interpreter for Solomonoff induction.

Programs are binary strings interpreted as instructions for a simple
register machine.  The design emphasises enumerability and prefix-free
encoding over expressiveness — we just need a universal language whose
programs can be systematically listed by length.

Instruction set (2-bit opcodes, 2-bit operands where applicable):
    00 xx  — WRITE x (output the single bit x & 1)
    01 xx  — MOVE  x (move tape head: 0=left, 1=right)
    10 xx  — FLIP    (flip the current tape cell, ignore operand)
    11 xx  — JUMP x  (if current tape cell == 1, jump back x instructions)

The tape is infinite in both directions, initialized to 0.
Output is a sequence of bits produced by WRITE instructions.

Prefix-free encoding
--------------------
We use a self-delimiting wrapper so that no valid program description is
a prefix of another:

    encode(bits) = '1'*len(bits) + '0' + bits

So a 3-bit program body "010" is encoded as "11100010".
The prior for a program of body-length n is 2^{-(2n+1)}, and the Kraft
sum over all programs converges:  Σ_{n≥0} 2^n · 2^{-(2n+1)} = 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple


@dataclass
class ExecutionResult:
    """Result of running a program."""
    output: str  # binary string of output bits
    halted: bool  # True if the program terminated before the step limit
    steps_used: int


def decode_prefix_free(bitstring: str) -> Optional[Tuple[str, str]]:
    """Decode one prefix-free program from the start of *bitstring*.

    Returns (program_body, remainder) or None if the bitstring is not
    a valid prefix-free encoding.
    """
    # Count leading 1s
    length = 0
    for ch in bitstring:
        if ch == '1':
            length += 1
        elif ch == '0':
            break
        else:
            return None
    # After the unary length prefix, consume the '0' delimiter
    consumed = length + 1  # the unary 1s + the 0
    if consumed > len(bitstring):
        return None
    body = bitstring[consumed:consumed + length]
    if len(body) < length:
        return None
    remainder = bitstring[consumed + length:]
    return body, remainder


def encode_prefix_free(body: str) -> str:
    """Prefix-free encode a program body."""
    return '1' * len(body) + '0' + body


def prefix_free_length(body_length: int) -> int:
    """Total encoded length for a body of the given length."""
    return 2 * body_length + 1


def run(program_body: str, max_steps: int = 1000) -> ExecutionResult:
    """Execute a program body and return the result.

    The program body is a binary string interpreted as a sequence of
    4-bit instructions (2-bit opcode + 2-bit operand).  Instructions
    beyond the end of the program are no-ops; execution wraps around
    only via JUMP.
    """
    output_bits: List[str] = []
    tape: dict[int, int] = {}  # sparse tape, default 0
    head = 0
    pc = 0  # instruction counter (in units of 4-bit chunks)

    num_instructions = len(program_body) // 4
    if num_instructions == 0:
        return ExecutionResult(output="", halted=True, steps_used=0)

    steps = 0
    while steps < max_steps:
        if pc < 0 or pc >= num_instructions:
            # Fell off the program — halt
            break

        base = pc * 4
        opcode = program_body[base:base + 2]
        operand = program_body[base + 2:base + 4]
        operand_val = int(operand, 2) if len(operand) == 2 else 0

        if opcode == '00':
            # WRITE: output the low bit of operand
            output_bits.append(str(operand_val & 1))
        elif opcode == '01':
            # MOVE: 0/2 = left, 1/3 = right
            if operand_val & 1:
                head += 1
            else:
                head -= 1
        elif opcode == '10':
            # FLIP current tape cell
            tape[head] = 1 - tape.get(head, 0)
        elif opcode == '11':
            # JUMP: if tape[head] == 1, jump back operand_val instructions
            if tape.get(head, 0) == 1:
                pc -= operand_val
                if pc < 0:
                    pc = 0
                steps += 1
                continue  # skip the pc += 1 below

        pc += 1
        steps += 1

    halted = (pc < 0 or pc >= num_instructions) and steps < max_steps
    return ExecutionResult(
        output="".join(output_bits),
        halted=halted,
        steps_used=steps,
    )


def enumerate_programs(max_body_length: int) -> List[str]:
    """Yield all program bodies from length 0 up to max_body_length.

    Since programs must have lengths that are multiples of 4 to contain
    whole instructions, we only include lengths 0, 4, 8, 12, ...
    """
    bodies: List[str] = []
    # Length 0: the empty program (halts immediately, no output)
    bodies.append("")
    for length in range(4, max_body_length + 1, 4):
        for i in range(2**length):
            bodies.append(format(i, f'0{length}b'))
    return bodies
