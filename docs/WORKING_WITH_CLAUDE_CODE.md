# How to work with Claude Code like an expert

The main idea: **you are the tech lead, Claude Code is a fast developer.**
A tech lead does not write every line. A tech lead decides *what* to build, *why*,
*how we know it works*, and then **reviews** the result.

---

## 1. The 5-part prompt

Every good request has these 5 parts. Copy this template:

```
GOAL:     what I want, in one sentence
CONTEXT:  files involved, what already exists, why we need it
RULES:    constraints (style, libraries, what NOT to touch)
DONE =    how we check it works (tests, a command, an output)
MODE:     "plan first, wait for my OK" or "do it directly"
```

### Bad vs good: the same task

Bad:
```
add a new failure
```
Claude has to guess everything: which failure, where, how to test it.

Good:
```
GOAL: add a failure type "wrong_final_format": the agent has the right value but writes it in a bad format.
CONTEXT: injectors are in src/agentautopsy/inject.py; IgnoredObservation fires at the same moment.
RULES: follow the existing Injector pattern; use the rng passed in; no new dependencies.
DONE = a new test proves these traces fail but still contain the value; all tests pass.
MODE: explain your plan in 3 lines first, then do it.
```

---

## 2. The expert workflow: Explore -> Plan -> Build -> Verify -> Review

| Step | What you say to Claude | Why |
|---|---|---|
| Explore | "Read inject.py and runner.py and explain how an injection reaches the trace. Don't change code." | You understand before changing. |
| Plan | "Propose a plan for X. List the files you will change. Wait for my OK." | Mistakes are cheap to fix in a plan, expensive in code. |
| Build | "OK, do it. Small steps." | |
| Verify | "Run the tests and show me the output." | Never accept "it works" without proof. |
| Review | "What are the weak points of what you just did? What edge cases did you not test?" | Claude is good at criticising its own work when you ask. |

---

## 3. Phrases that experts use

- **"Don't change code yet, just explain."** Use it to learn and explore.
- **"Ask me questions before you start if something is unclear."** Prevents wrong guesses.
- **"What are 2-3 ways to do this, and which do you recommend and why?"** You learn the trade-offs.
- **"Show me proof: run the tests / show the output."**
- **"Explain this like I will be asked about it in an interview."**
- **"Keep it minimal. Don't refactor other code."** Stops changes from spreading.
- **"Why did you choose X instead of Y?"** Always ask this at least once per task.

---

## 4. Review checklist (use it after every task)

1. Do I understand every changed line? If not, ask: "explain lines 40-60 of inject.py".
2. Did the tests run, and did I see them pass?
3. Did Claude change files I did not expect? (`git diff --stat`)
4. Is there a new test for the new behaviour?
5. Could I explain this change to a recruiter in 2 sentences?

---

## 5. Habits

- **CLAUDE.md** at the project root holds the permanent rules. Claude reads it every session,
  so you don't repeat yourself. Update it when you find yourself repeating a rule.
- **Commit after each working step** (`git add . ; git commit -m "..."`), so you can always go back.
- **One task per request.** Three tasks in one prompt = lower quality on all three.
- **Give errors in full.** Paste the whole error message, not "it doesn't work".
- **Write code yourself sometimes.** Then ask Claude to review it. This is how you learn fastest.
