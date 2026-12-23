# Check prefix reuse around an embedding

An embedding resets the session, so the conversation before it can no longer share a prefix. [The chat example](../../sdk/examples/prefix_chat.rs) now embeds a text between two turns. It requires that the repeated conversation reuses nothing, that its next turn reuses the prefix again, and that every output equals the one from whole prompts.

The example builds and passes the repository checks on Linux. It has not run on a device.
