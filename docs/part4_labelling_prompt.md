# Part 4: prompt used to label the validation sample with ChatGPT

Paste everything between the lines into ChatGPT, then attach `data/topics/validation_sample.csv`. Save its answer as `data/topics/validation_labels_chatgpt.csv` and score it with:

```bash
.venv/bin/python scripts/validate_topics.py --labels data/topics/validation_labels_chatgpt.csv --annotator "ChatGPT (GPT astra 6.2, labelled 2026-11-21)" --name chatgpt
```

Put the ChatGPT model name and the date in `--annotator`, as above, so the report records them. The report says this measures agreement with ChatGPT, not validation by hand. Also label about 60 of the same rows yourself, without looking at ChatGPT's answers, in `data/topics/validation_labels_human_v2.csv`, and score them against ChatGPT's labels:

```bash
.venv/bin/python scripts/validate_topics.py --labels data/topics/validation_labels_human_v2.csv --annotator human --name human --compare data/topics/validation_labels_chatgpt.csv --compare-annotator ChatGPT
```

Agreement between you and ChatGPT on those rows is what makes the ChatGPT labels credible. Each run writes its own `reports/part4_validation_<name>.*` files. Rerun `scripts/analyze_topics.py` afterwards so the topics report quotes the numbers.

---

You are helping with a university data-mining project (ASU CSE 575). We study r/learnprogramming, a Reddit forum where people ask programming questions. We sort every question into one subject topic, then measure how many different people answer questions in each topic, and whether some topics depend on only a few helpers.

Our topic labels come from keyword rules. To check how accurate those rules are, we need an independent label for a random sample of 300 questions. **You are that independent labeller.** You will not see the keyword rules' answers, and you should not try to guess them. Read each question as a knowledgeable person would, and decide what it is really about.

## Input

The attached CSV has one row per question, with these columns:

- `post_id`: an ID. Copy it exactly.
- `month`: when it was posted.
- `title`: the question title.
- `flair`: an optional tag chosen by the poster. It is often empty, and often describes the kind of post ("Debugging", "Code Review", "Topic") rather than the subject.
- `body_excerpt`: up to 500 characters of the question text, or `(body removed)` if a moderator or the author deleted it. Usernames are masked as `u/[user]`.
- `human_topic`, `notes`: empty. You fill these in.

## Allowed labels

Use exactly one of these lowercase labels per row:

| Label | Use it when the question is mainly about |
|---|---|
| `data_ml` | Data science, data analysis, statistics, machine learning, AI, LLMs and ChatGPT as a subject, NumPy, pandas, Jupyter, R, MATLAB, computer vision, NLP |
| `databases` | SQL, MySQL, PostgreSQL, SQLite, MongoDB, Firebase, Redis, database design, queries |
| `mobile_game` | Android, iOS, Swift, Flutter, Dart, React Native, mobile apps, game development, Unity, Unreal, Godot, Pygame |
| `web` | Websites and web apps: HTML, CSS, JavaScript, TypeScript, React, Node, Angular, Vue, PHP, Ruby/Rails, Django, Flask, APIs and HTTP, front end and back end, full stack, browsers, JSON |
| `python` | The Python language itself: syntax, errors, pip, virtual environments, Tkinter, scripts. Use this when no domain above applies. |
| `java_jvm` | Java, Kotlin, Scala, Spring, Maven, Gradle, IntelliJ, JavaFX, Swing |
| `csharp_dotnet` | C#, .NET, ASP.NET, Blazor, WPF, WinForms, Visual Basic |
| `c_systems` | C, C++, Rust, Go, pointers, memory, segfaults, compilers such as gcc and clang, CMake, assembly, embedded systems, Arduino, Raspberry Pi |
| `dsa` | Algorithms and data structures: Big-O, recursion, sorting, searching, linked lists, trees, graphs, dynamic programming, LeetCode-style problems |
| `tools` | Developer tools and environments: Git and GitHub, VS Code, IDEs, Linux, the terminal, shells, Docker, operating systems, cloud services such as AWS and Azure, installing or setting things up |
| `career_learning` | Learning to program in general, and careers: which language to learn, where to start, courses, bootcamps, books, degrees, motivation, burnout, jobs, interviews, resumes, internships, portfolios |
| `other` | A programming question that fits none of the topics above |
| `unclear` | There isn't enough information to decide, for example a vague title with the body removed |

## Rules

1. **Pick the subject the asker needs help with,** not every word that appears. "I'm a beginner and my Python loop prints the wrong number" is `python`, not `career_learning`.
2. **Frameworks and libraries go to their application domain.** Django and Flask go to `web`, pandas and TensorFlow to `data_ml`, Unity to `mobile_game`, Spring to `java_jvm`. A Python question about a pandas DataFrame is `data_ml`. A Python question about a Flask route is `web`.
3. **When two topics both apply, choose the one the question cannot be answered without.**
   - "SQL query from my Node app returns nothing" → `databases`, because the problem is the query.
   - "How do I deploy my React app with Docker?" → `tools`, because the problem is deployment.
4. **If it's a language question with no domain, use the language topic.** "C# vs Java for a first job" is `career_learning`, because the subject is the career choice.
5. **Questions that aren't tied to any language go to `career_learning`.** That covers "how do I get better at programming", "is it too late to learn at 30" and "best course for beginners".
6. **Algorithm or data-structure exercises go to `dsa`,** whatever language they're written in.
7. **Use the title, flair and body excerpt together.** If the body is `(body removed)` and the title alone can't decide, use `unclear`. Do not guess.
8. **Use `other` only when it really is about something else,** such as maths, hardware, a general question about computers, or a meta post about the subreddit.
9. **Label every row independently.** Don't try to balance the labels.

## Output

Return a CSV file, or a CSV code block if you can't make files, with exactly these three columns and a header row:

```
post_id,human_topic,notes
```

- Give exactly one output row for every input row, in the same order. Don't skip, merge or add rows. Check that you return 300 rows.
- `human_topic` must be one of the allowed labels above, in lowercase.
- `notes` is optional and at most 15 words. Use it when you were torn between two labels, for example "web vs databases; the problem is the SQL query". Wrap `notes` in double quotes if it contains a comma.
- Don't write any other text inside the CSV.

If the file is too long to finish in one answer, stop after a complete row and tell me the last `post_id` you labelled. I'll reply "continue", and you carry on from the next row with no header.

---
