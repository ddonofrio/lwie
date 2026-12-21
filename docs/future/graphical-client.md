# Graphical client

The [terminal client](../../cli/README.md) and [HTTP service](../../daemon/README.md) establish the behavior for a future graphical client.

A visual application can use the [local control client](../../control/README.md) to start a conversation with a resident model, show the selected hardware and module, and explain when a setting takes effect. Draw controls from the SDK's option descriptions. Each control shows the default, current value and owner. Preserve the user's explicit choice through export.

Verify the graphical workflow by loading the same file through each client, changing one setting and comparing the resulting snapshots. Closing a window leaves the model available to other applications. Offer separate controls for releasing the model and shutting down the service.
