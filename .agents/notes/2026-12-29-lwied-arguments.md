# Start no service for an argument

## Problem

`lwied` ignored its arguments, so `lwied --help` started a service on the ports and the folder of the user. That happened on the Mac mini during the checks of the fan helper and stood in the way of a timing.

## Change

`--help` and `--version` answer and end. Any other argument is an error with status 2. `lwied` needs none: its settings are in `config.json`.

## Validation

The service test runs the three cases and checks that no file appears in the folder of the service.
