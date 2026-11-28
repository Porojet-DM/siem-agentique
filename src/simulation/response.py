"""
Agent 3 - simulation of the response to threats.

No real firewall is touched: this module only simulates what a SOC / SOAR tool
would do with each decision, so the demo can show the end-to-end behaviour.

UNSW-NB15 train/test files contain no IP address, so hosts are SIMULATED:
event i belongs to "host-(i mod n_hosts)".
"""

from collections import Counter

from src.agent3_config import ACTIONS


class ResponseSimulator:
    def __init__(self, n_hosts=250):
        self.n_hosts = n_hosts
        self.quarantined = set()
        self.tickets = []
        self.counts = Counter()

    def host_for(self, event_id):
        return f"host-{int(event_id) % self.n_hosts:03d}"

    def handle(self, event_id, decision, confidence):
        host = self.host_for(event_id)
        action = ACTIONS[decision]

        if decision == "Isolate":
            if host in self.quarantined:
                action = "already_isolated"
                message = f"{host} is already in quarantine"
            else:
                self.quarantined.add(host)
                message = f"{host} moved to the quarantine VLAN"
        elif decision == "Alert":
            priority = "P2" if confidence >= 0.9 else "P3"
            ticket_id = len(self.tickets) + 1
            self.tickets.append({"ticket": ticket_id, "host": host, "priority": priority})
            message = f"ticket #{ticket_id} ({priority}) sent to the SOC for {host}"
        else:
            message = f"{host} stays under routine monitoring"

        self.counts[action] += 1
        return {"event_id": int(event_id), "host": host, "decision": decision,
                "action": action, "message": message}

    def run(self, event_ids, decisions, confidences):
        for e, d, c in zip(event_ids, decisions, confidences):
            self.handle(e, d, c)
        return self.summary()

    def summary(self):
        priorities = Counter(t["priority"] for t in self.tickets)
        return {
            "simulated_hosts": self.n_hosts,
            "actions": dict(self.counts),
            "alerts_opened": len(self.tickets),
            "alerts_by_priority": dict(priorities),
            "unique_hosts_quarantined": len(self.quarantined),
            "note": "Hosts are simulated (UNSW-NB15 has no IP address); no real action is performed.",
        }
