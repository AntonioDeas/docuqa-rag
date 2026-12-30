# Python Study Notes (Sample Document)

Short, self-written notes for learning Python basics. Written for the
DocuQA demo.

## Variables and types

Python is dynamically typed: you do not declare a variable's type, you just
assign a value, for example `name = "Ada"` or `count = 42`. The most common
built-in types are `int`, `float`, `str`, `bool`, `list`, `dict`, and `set`.

## Lists and dictionaries

A list is an ordered collection written with square brackets, like
`scores = [10, 20, 30]`. A dictionary maps keys to values with curly braces,
like `person = {"name": "Ada", "age": 36}`. Lists are best when order
matters; dictionaries are best when you look things up by name.

## Functions

Define a function with the `def` keyword. Functions can take arguments and
return a value with `return`. Small, single-purpose functions are easier to
test and reuse than one long script.

## Virtual environments

A virtual environment isolates a project's packages from the rest of the
system. Create one with `python -m venv .venv`, activate it, then install
packages with `pip`. Always pin what you installed into a `requirements.txt`
file so other people can reproduce your setup.

## Reading files

Use a `with` block when opening files so Python closes them for you even if
an error occurs: `with open("notes.txt") as f: text = f.read()`.
