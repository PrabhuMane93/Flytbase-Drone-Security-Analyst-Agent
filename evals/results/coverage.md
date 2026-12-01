| Case | Should alert? | Coverage on | Coverage off |
|---|---|---|---|
| Stays 150 s, always watched | yes | confirmed | confirmed |
| Stays 90 s, always watched | no | none | none |
| Three real visits, whole site watched | yes | confirmed | confirmed |
| Two real visits, whole site watched | no | none | none |
| Stays 200 s, drone looks away for 20 s at a time | yes | possible | none |
| Leaves and returns while the drone is away | no | possible | none |
| Car never leaves, drone looks away for 20 s at a time | no | possible | confirmed |
| Three real visits, partly watched | yes | possible | confirmed |
| Car never leaves, two 15 s analysis failures | no | possible | confirmed |
| Stays 150 s, one 15 s analysis failure | yes | confirmed | none |

5 cases should alert and 5 shouldn't.
Coverage on: {'false confirmed': 0, 'false possible': 3, 'missed': 0, 'real: confirmed': 3, 'real: possible': 2}
Coverage off: {'false confirmed': 2, 'false possible': 0, 'missed': 2, 'real: confirmed': 3, 'real: possible': 0}
