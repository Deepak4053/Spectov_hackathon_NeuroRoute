export const knowledge = [
  { id: "billing-annual", title: "Annual refund policy", section: "Billing · §1.1", topic: "annual subscription plan refund cancel money purchase window days reimbursement",
    facts: [{ key: "days", text: "Annual plan purchases are eligible for a full refund within 14 calendar days of the initial purchase." }, { key: "channel", text: "Submit the request through Billing → Request refund in the Northstar dashboard." }] },
  { id: "billing-monthly", title: "Monthly refund policy", section: "Billing · §1.2", topic: "monthly subscription plan refund cancel money purchase window days reimbursement",
    facts: [{ key: "days", text: "Monthly subscription payments are non-refundable. You can cancel any time and keep access until the end of the billing period." }] },
  { id: "workspace-export", title: "Workspace exports", section: "Workspace · §2.1", topic: "workspace data export download owner formats json csv",
    facts: [{ key: "format", text: "Workspace owners can export activity as CSV or JSON from Settings → Data export." }, { key: "delivery", text: "The download link expires after 48 hours." }] },
  { id: "security-keys", title: "API credential rotation", section: "Security · §3.1", topic: "api key credential rotation rotate token grace overlap revoke service security",
    facts: [{ key: "grace", text: "When you rotate a Northstar API credential, the previous key remains valid for 24 hours so services can switch safely." }, { key: "revoke", text: "Workspace administrators can revoke the previous key immediately from Security → API keys." }] },
  { id: "support-priority", title: "Priority support", section: "Support · §4.1", topic: "enterprise support priority response sla first service ticket hours",
    facts: [{ key: "sla", text: "Critical Enterprise support tickets have a first-response target of 2 hours, including weekends." }] },
  { id: "roles-guest", title: "Guest permissions", section: "Workspace · §2.2", topic: "guest role access invite external collaborators permission projects billing",
    facts: [{ key: "scope", text: "Guests can see only the projects they are explicitly invited to. They cannot open workspace billing or security settings." }] },
  { id: "security-audit", title: "Audit log retention", section: "Security appendix · §A.1", deep: true, topic: "security retention audit logs logging retained keep history enterprise days northstar",
    facts: [{ key: "retention", text: "Northstar retains Enterprise audit logs for 365 days. Standard workspace audit logs are retained for 90 days." }] },
  { id: "billing-seat", title: "Seat billing", section: "Billing appendix · §A.2", deep: true, topic: "seat user member billing prorate prorated added midcycle mid cycle upgrade charge",
    facts: [{ key: "proration", text: "Northstar prorates seats added mid-cycle based on the remaining days in the current billing period." }] },
  { id: "restore-trash", title: "Deleted projects", section: "Workspace · §2.3", topic: "restore deleted projects trash recover deletion owner days recycle bin",
    facts: [{ key: "days", text: "A workspace owner can restore a deleted project from Trash within 30 days." }] },
  { id: "data-location", title: "Data residency", section: "Security appendix · §A.3", deep: true, topic: "data residency region geography eu european union frankfurt storage host",
    facts: [{ key: "region", text: "For an EU-resident Northstar workspace, primary data and backups are stored in Frankfurt, Germany." }] },
  { id: "sso-setup", title: "Single sign-on", section: "Security · §3.2", topic: "sso single sign on saml identity provider enterprise authentication login",
    facts: [{ key: "protocol", text: "Enterprise workspaces can configure SAML 2.0 single sign-on in Security → Authentication." }] },
  { id: "notifications", title: "Notification digests", section: "Workspace · §2.4", topic: "notification digest email schedule daily weekly settings personal",
    facts: [{ key: "schedule", text: "Members can switch email digests between daily, weekly, and disabled in their personal notification settings." }] }
];

export const quickFacts = [
  { aliases: [/\bcapital of france\b/i, /\bfrance'?s capital\b/i], answer: "The capital of France is Paris." },
  { aliases: [/\bplanet\b.*\bred planet\b/i, /\bred planet\b/i], answer: "Mars is known as the Red Planet." },
  { aliases: [/\bchemical (?:symbol|sign) for gold\b/i, /\bgold'?s chemical symbol\b/i], answer: "The chemical symbol for gold is Au." },
  { aliases: [/\b(?:days|day)\b.*\b(?:leap year)\b/i], answer: "A leap year has 366 days." },
  { aliases: [/\b(?:html stand for|expand html|html full form)\b/i], answer: "HTML stands for HyperText Markup Language." },
  { aliases: [/\b(?:largest|biggest) (?:planet|of the planets)\b/i], answer: "Jupiter is the largest planet in the Solar System." },
  { aliases: [/\bwhy (?:is )?the sky (?:is )?blue\b/i], answer: "Air molecules scatter shorter blue wavelengths of sunlight more than longer red wavelengths. This is called Rayleigh scattering." },
  { aliases: [/^(?:hi|hello|hey)[! .]*$/i], answer: "Hello! Ask me about the Northstar workspace handbook, give me a calculation, or attach an image or audio file." }
];
