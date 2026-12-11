"""Functions that write the numerical.dat files.

Each value takes one line: label = value  unit  # comment
f is a text file opened with open(path, "w").
"""


# Header of the file: title line and a line of dashes.
def write_header(f, title):
    f.write("# " + title + "\n")
    f.write("#" + "-" * 99 + "\n")


# Empty line, then the section name in square brackets.
def write_section(f, name):
    f.write("\n[" + name + "]\n")


# Comment line.
def write_note(f, text):
    f.write("# " + text + "\n")


# One value. Very large or very small numbers are written in scientific notation.
def write_value(f, label, value, unit="", comment=""):
    if isinstance(value, str):
        text = value
    elif value != 0 and (abs(value) >= 1e6 or abs(value) < 1e-2):
        text = f"{value:.6e}"
    else:
        text = f"{value:.6g}"
    line = f"{label:<58s} = {text:>16s}  {unit}"
    if comment != "":
        line = f"{line:<92s} # {comment}"
    f.write(line.rstrip() + "\n")
