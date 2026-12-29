# Keep the daemon when a client leaves at once

A client that connected to the control socket and closed it before the daemon had accepted ended the whole service on macOS, with the loaded model. `peer_cred` gives an error there for a peer that has left, and `control::accept` returned it. Such a connection is now passed over, as one of another user is. Every other error of `accept`, such as no file left to open, ended the service in the same way. It is now logged once and tried again after 100 ms. No test provokes that one.

It came to light in `scripts/service_test.py`. The test took the file of the socket as a sign that the daemon accepts, and was refused once on macOS, because `bind` makes that file just before `listen`. It now tries to connect until that succeeds, and `test_a_client_that_leaves_at_once_ends_no_service` does so 50 times.
