# Hotspot Agent — Business Overview

## Product Summary

**One-liner:** Shared rules layer for your team's AI coding tools.

**What it does:**
1. Auto-discovers coding rules and patterns from your codebase
2. Surfaces questions where AI tools would struggle (human answers become rules)
3. Team members can add/edit rules collaboratively
4. Serves rules to all AI coding tools (Cursor, Copilot, Windsurf) via MCP

**Core insight:** Every team using AI coding tools needs a single source of truth for "how we code here" that works across all tools.

---

## The Problem

### Current Pain Points

| Pain | Impact |
|------|--------|
| AI doesn't know your conventions | Wastes time fixing AI output |
| Each dev has their own rules | Inconsistent code quality |
| Rules scattered across tools | Cursor config ≠ Copilot config |
| Tribal knowledge isn't captured | AI makes same mistakes repeatedly |
| Onboarding is slow | New devs don't know team patterns |

### Who Feels This Pain Most

- **Teams of 10-50 devs** using AI tools daily
- **Complex codebases** with non-obvious patterns
- **Teams with strict standards** (fintech, healthcare, enterprise)
- **Fast-growing teams** with frequent onboarding

---

## The Solution

```
┌─────────────────────────────────────────────────────────────┐
│                                                             │
│   Dev A adds rule ──┐                                       │
│   Dev B adds rule ──┼──▶  Shared Rules  ──▶  All AI Tools  │
│   Auto-discovered ──┘      (one source)      (Cursor,       │
│                                               Copilot,      │
│                                               Windsurf)     │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### Key Differentiators

1. **Auto-discovery** — Don't start from zero; AI analyzes codebase and suggests rules
2. **Tool-agnostic** — Works with any AI coding tool via MCP
3. **Team collaboration** — Everyone contributes, rules stay consistent
4. **Human-in-the-loop** — Surfaces the right questions for humans to answer

---

## Target Market

### Ideal Customer Profile (ICP): AI-Native Startups

**Primary target:** VC-backed startups (YC, a16z, Sequoia, etc.) with 5-30 engineers

| Why This ICP | Benefit |
|--------------|---------|
| **Already use AI tools heavily** | They feel the pain daily |
| **Fast decision makers** | No procurement, founder says yes |
| **Have budget** | VC-backed, willing to spend on dev tools |
| **Early adopters** | Will try new tools, give feedback |
| **Tight-knit community** | Word-of-mouth spreads fast |
| **Understand the problem** | Building with AI, they get it |

### ICP Breakdown

| Segment | Priority | Typical Size | Revenue Potential |
|---------|----------|--------------|-------------------|
| **YC startups (current batch + recent)** | 🔥 Highest | 5-15 devs | $50-150/mo |
| **AI/ML startups** | 🔥 Highest | 5-20 devs | $50-200/mo |
| **Dev tools startups** | High | 5-15 devs | $50-150/mo |
| **VC-backed seed/Series A** | High | 10-30 devs | $100-300/mo |
| **Bootstrapped startups** | Medium | 3-10 devs | $30-100/mo |
| **Enterprise** | Later | 50+ devs | $500+/mo |

### Why NOT Enterprise First

| Enterprise | Startups |
|------------|----------|
| 6-12 month sales cycle | Days to weeks |
| Procurement, legal, security reviews | Founder approval |
| Need enterprise features first | Core product is enough |
| High CAC | Low CAC (community, word-of-mouth) |
| Slow feedback | Fast iteration |

### Market Timing

- AI coding tool adoption is exploding (Cursor: 100k+ users, Copilot: millions)
- YC W25 batch is heavily AI-focused
- Startups are actively figuring out AI coding workflows
- **Window: 12-18 months** before major players potentially build this

---

## Competition & Alternatives

| Alternative | Pros | Cons |
|-------------|------|------|
| `.cursorrules` in repo | Free, built-in | Cursor-only, no collaboration |
| Copy-paste configs | Free | Manual, inconsistent |
| Wiki/Notion docs | Free, familiar | AI tools can't read them |
| Do nothing | No cost | Wasted time, inconsistent code |
| **This product** | Cross-tool, collaborative, auto-discovery | Paid, new tool to adopt |

### Competitive Moat

| Moat Type | Strength | Notes |
|-----------|----------|-------|
| Network effects | Medium | More team members = more rules = more value |
| Switching costs | Medium | Once team relies on it, hard to leave |
| Integrations | Medium | Multi-tool support is defensible |
| Technology | Low | Replicable in weeks |
| Brand/community | Potential | First mover advantage if open source |

---

## Business Model

### Pricing Tiers

| Tier | Price | Features |
|------|-------|----------|
| **Free** | $0 | 1 project, 3 users, community support |
| **Team** | $10/seat/mo | Unlimited projects, team features, priority support |
| **Enterprise** | Custom | SSO, audit logs, on-prem, SLA, dedicated support |

### Why $10/seat Works

| Team Size | Monthly | Annual | Psychology |
|-----------|---------|--------|------------|
| 5 devs | $50 | $600 | "Cheaper than one lunch" |
| 10 devs | $100 | $1,200 | "Less than a Figma seat" |
| 20 devs | $200 | $2,400 | "No-brainer if it saves time" |
| 50 devs | $500 | $6,000 | "Still under radar for procurement" |

**Key insight:** $10/seat is low enough that founders approve instantly, but scales to real revenue as teams grow.

### Revenue Model

```
Free tier (adoption) → Team tier (revenue) → Enterprise (expansion)
```

### Unit Economics (Target)

| Metric | Target | Notes |
|--------|--------|-------|
| CAC | <$100 | Product-led, word-of-mouth |
| ACV (Startup team) | $1,200/year | 10 seats × $10 × 12 |
| ACV (Scale-up) | $6,000/year | 50 seats × $10 × 12 |
| ACV (Enterprise) | $20,000+/year | Custom pricing |
| Gross margin | 85%+ | Low infra costs |
| Net revenue retention | 120%+ | Teams add seats as they grow |

---

## Go-to-Market Strategy

### ICP-Focused: AI-Native Startups

```
YC/VC Startups → Early Adopters → Word-of-mouth → Broader Market
```

### Phase 1: YC & Startup Community (Months 1-3)

**Goal:** Get 50 YC/VC-backed startups using the product

**Tactics:**
- Post in YC Slack/forums (if you have access)
- DM founders on Twitter/LinkedIn who tweet about Cursor/Copilot
- Launch on Hacker News (high YC founder readership)
- Offer free onboarding calls to first 20 startups
- Ask for intros from your network to YC founders

**Why this works:**
- YC founders talk to each other constantly
- One happy customer = 5 referrals
- They'll give brutally honest feedback
- Zero CAC if word-of-mouth kicks in

**Target:**
- 50 startups using the product
- 10 paying teams
- 5 case studies / testimonials

### Phase 2: Expand in Startup Ecosystem (Months 4-8)

**Goal:** $20k MRR from startup customers

**Tactics:**
- Case studies from Phase 1 customers
- Content: "How [YC Startup] uses AI coding tools"
- Sponsor/speak at startup events (AI meetups, demo days)
- Partner with VC portfolio support teams
- Product Hunt launch

**Channels:**
| Channel | Cost | Expected Results |
|---------|------|------------------|
| Hacker News | Free | High-intent traffic |
| Twitter/X | Free | Founder audience |
| YC community | Free | Direct ICP access |
| Dev tool newsletters | $500-2k | Targeted reach |
| Podcast appearances | Free | Credibility |

**Target:**
- 200 teams using the product
- 50 paying teams
- $20k MRR

### Phase 3: Scale & Expand (Months 9-18)

**Goal:** $100k MRR, begin enterprise motion

**Tactics:**
- Hire first sales person (focus on Series A/B startups)
- Enterprise features for larger startups (SSO, audit)
- Expand to scale-ups (50-200 engineers)
- Consider enterprise outbound (but keep startup focus)

**Target:**
- 500+ teams
- 150 paying teams
- $100k MRR

---

### Distribution Channels Ranked (For Startups)

| Channel | Effort | Impact | Priority |
|---------|--------|--------|----------|
| **Direct outreach to YC founders** | Low | Very High | 🔥 Do first |
| **Hacker News launch** | Low | High | 🔥 Do first |
| **Twitter/X content** | Medium | High | High |
| **Referrals from happy customers** | Low | Very High | High |
| **YC Slack/forums** | Low | High | High |
| **Product Hunt** | Medium | Medium | Medium |
| **Dev newsletters** | Medium | Medium | Medium |
| **Paid ads** | High | Low | Skip for now |
| **Enterprise outbound** | High | Low (early) | Later |

---

## Financial Projections (Startup-Focused)

| Metric | Year 1 | Year 2 | Year 3 |
|--------|--------|--------|--------|
| Free teams | 500 | 2,000 | 5,000 |
| Paid teams | 50 | 200 | 500 |
| Avg seats per team | 10 | 12 | 15 |
| Paid seats | 500 | 2,400 | 7,500 |
| ARR (@ $10/seat) | $60k | $288k | $900k |
| Scale-up/Enterprise ARR | $40k | $200k | $600k |
| **Total ARR** | **$100k** | **$488k** | **$1.5M** |

### Math Breakdown

```
Year 1:
- 50 paid teams × 10 avg seats × $10/mo × 12 = $60k
- 5 larger teams × $8k avg/year = $40k
- Total: $100k ARR

Year 2:
- 200 paid teams × 12 avg seats × $10/mo × 12 = $288k  
- 25 larger teams × $8k avg/year = $200k
- Total: ~$488k ARR
```

### Why This Works

| Factor | Impact |
|--------|--------|
| Low price ($10/seat) | Easy "yes", fast adoption |
| Seat expansion | Teams grow, revenue grows automatically |
| Low CAC | Word-of-mouth in startup community |
| Net revenue retention | 120%+ as teams add devs |

**Path to $1M ARR:** ~24 months (capital-efficient, sustainable growth)

---

## Risks & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|------|------------|--------|------------|
| **Cursor/Copilot build this** | High | High | Move fast, establish community, multi-tool support |
| **Teams won't pay** | Medium | High | Validate with 10 teams before building |
| **Auto-discovery quality is poor** | Medium | Medium | Human curation as fallback |
| **MCP adoption stalls** | Low | High | Support multiple integration methods |
| **Market too small** | Low | High | Expand to adjacent use cases |

### Platform Risk Assessment

AI coding tools could build native rules management. However:
- They're competitors (Cursor vs Copilot vs Windsurf)
- Unlikely to build cross-tool solution
- Your value is being the **neutral layer**
- First-mover advantage matters

---

## Decision Framework

### Go Venture Path If:

- ✅ 6+ out of 10 teams say "I'd pay $10/seat/mo for this"
- ✅ You want to raise capital and go all-in
- ✅ You have 3-5 years to commit
- ✅ Enterprise sales experience/network

### Go Open Source + Paid Cloud If:

- ✅ You want to validate before heavy investment
- ✅ Lower risk is preferred
- ✅ Building community/brand is valuable to you
- ✅ Can bootstrap initially

### Keep as Side Project If:

- ✅ Not sure about full-time commitment
- ✅ Want to solve the problem, not build a company
- ✅ Happy with consulting/portfolio outcome

---

## Immediate Next Steps

### Week 1: Validate with Startup Founders

**Goal:** Talk to 10 startup founders/CTOs who use AI coding tools

**How to find them:**
- Twitter: Search "cursor ai" or "copilot" + "startup" or "YC"
- LinkedIn: Filter for YC founders, then check who tweets about AI tools
- Your network: Ask for intros to technical founders
- YC co-founder matching: If you have access

**Questions to ask:**
1. "How does your team use AI coding tools today?"
2. "How do you handle conventions/rules across the team?"
3. "What mistakes does AI make repeatedly in your codebase?"
4. "Would you pay $10/seat/mo for a tool that solves this?"

**Success criteria:** 6+ say "yes, I'd pay"

**Why $10/seat works in validation:** It's low enough that founders don't hesitate, but "yes" at $10/seat means they'll pay $100-200/mo for their team.

### Weeks 2-4: Build MVP

- Core: auto-discover, store rules, serve via MCP
- Simple web UI for questions
- Open source from day one
- Keep it minimal — ship fast

### Weeks 5-6: Seed with 10 Startups

**Goal:** Get 10 YC/VC startups using the product (free)

**Tactics:**
- Personal outreach to founders you talked to in Week 1
- Offer white-glove onboarding
- Ask each for 2 introductions

### Weeks 7-8: Hacker News Launch

- Write a good Show HN post
- Focus on the problem, not features
- Be available to answer every comment
- Target: Front page + 20 new signups

### Week 9+: First Paying Customers

- Convert free users to paid
- Ask for testimonials / case studies
- Decide on next phase based on signals

---

## Summary

| Aspect | Assessment |
|--------|------------|
| **Problem** | Real and growing |
| **Timing** | Good (12-18 month window) |
| **ICP** | AI-native startups (YC, VC-backed) |
| **Why this ICP** | Lowest CAC, fastest sales cycle, best feedback |
| **Moat** | Medium (cross-tool + community) |
| **Risk** | Medium-high (platform risk) |
| **Recommendation** | Open source core + paid cloud |
| **GTM** | Startup community first, enterprise later |
| **Path to $1M ARR** | Achievable in 18-20 months |

**Bottom line:** AI-native startups are the perfect first customers — they feel the pain, move fast, and spread word-of-mouth. Start there, nail the product, then expand. Open source + paid cloud de-risks while preserving upside. Ship fast, validate with YC/VC founders, iterate.

