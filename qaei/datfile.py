"""Functions that write the numerical.dat files.

Each value takes one line: label = value  unit  # comment
f is a text file opened with open(path, "w").
"""


def write_header(f, title):
    f.write(f"# {title}\n#{'-' * 99}\n")


def write_section(f, name):
    f.write(f"\n[{name}]\n")


def write_note(f, text):
    f.write(f"# {text}\n")


def write_value(f, label, value, unit="", comment=""):
    if isinstance(value, str):
        text = value
    elif value != 0 and (abs(value) >= 1e6 or abs(value) < 1e-2):
        text = f"{value:.6e}"
    else:
        text = f"{value:.6g}"
    line = f"{label:<58s} = {text:>16s}  {unit}"
    if comment:
        line = f"{line:<92s} # {comment}"
    f.write(line.rstrip() + "\n")
