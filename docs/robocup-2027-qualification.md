# RoboCup 2027 qualification checklist (Humanoid Soccer League, Booster K1)

Goal: qualify Triton Droids for the RoboCup 2027 Humanoid Soccer League (HSL) with the Booster K1.
The competition is 15–21 June 2027 in Nuremberg, Germany.

Sources, read on 2026-12-21. The rules are still a draft: the final 2027 rulebook comes out in
spring 2027. Re-check the links below before each deadline.

| Source | Link |
|---|---|
| Call for participation (what to submit) | https://hsl.robocup.org/robocup-2027/call-for-participation/ |
| HSL 2027 page (dates) | https://hsl.robocup.org/robocup-2027/ |
| Submission portal | https://submission.robocuphumanoid.com/robocup-hsl-2027/ |
| TDP and letter of commitment templates | https://github.com/RoboCup-HumanoidSoccerLeague/TDP-Template |
| Rulebook (draft) | https://github.com/RoboCup-HumanoidSoccerLeague/HSL-Rules |
| GameController | https://github.com/RoboCup-HumanoidSoccerLeague/GameController |
| RoboCup Symposium (optional paper) | https://2027.robocup.org/symposium |
| HSL home, Discord | https://hsl.robocup.org/, https://discord.gg/67qGN8ycwz (the call links https://discord.gg/7hvdGpWb2f) |

## Deadlines

All AoE (Anywhere on Earth, UTC−12).

| Date | What | Required? |
|---|---|---|
| **2026-12-27** | **Pre-application**: basic team information in the portal | Encouraged; helps the organizers plan |
| **2027-01-24** | **Submission deadline**: video, TDP, letter of commitment, two reviewer emails | Required |
| 2027-01-27 to 2027-02-10 | We review two other teams' applications | Required: a missing or poor review hurts our own qualification |
| 2027-02-21 | Qualified teams announced | – |
| TBA | Early, regular and late registration | Required after qualifying |
| 2027-03-25 | RoboCup Symposium full paper (EasyChair, LNAI format, 12 pages; Open Platforms track 8 pages) | Optional |
| ~2027-05-15 | Updated hardware/software declaration, if either changed substantially (at least one month before the event) | Required if it applies |
| 2027-06-15 to 06-21 | RoboCup 2027 (set-up from 06-15); symposium 06-21 | – |
| 2027-10-15 | Code release announced on the league mailing list | Strongly encouraged; if the full code can't be released, at least the code of our novel contributions |

## Our division: Middle

The K1 is a **pre-approved standard platform** (rulebook, law 3) and is listed under the
**Middle division** (height ≤ 1.25 m, weight ≤ 25 kg). Unmodified pre-approved robots aren't measured
at inspection, but they still have to show they are unmodified and that the emergency stop works.
Adding hardware is allowed as long as the robot stays within the rules, but it may cost the
"unmodified" status. Ask the Technical Committee before changing the robot.

What the Middle division means for our software:

| Rule | Middle division value | Where we are |
|---|---|---|
| Ball | **FIFA size 3 or 4** (one size for everyone, announced at or before the event) | The kick trains on **FIFA size 1** (r = 7.7 cm, 0.2 kg, `booster/k1_mjlab/ball.py`). A size 3 or 4 ball is roughly r ≈ 9.5–10.5 cm and 0.3–0.4 kg. Retrain the kick for both. |
| Field surface | Artificial turf, about 20–30 mm high | Training uses a flat, rigid floor |
| Field size | 6 × 9 m up to 9 × 14 m | – |
| Players per team | 3 (Foundation games), 5 (Advanced games) | How many K1s do we have? |

## Application, part 1: pre-application (by 2026-12-27)

- [ ] Team leader creates a **new** account in the submission portal (the system was replaced; old accounts don't work)
- [ ] Team name
- [ ] Division: **Middle**
- [ ] URL of the team's home page
- [ ] Expected number of team members at RoboCup 2027
- [ ] Expected number of robots
- [ ] Expected robot types: Booster K1
- [ ] Everyone travelling is at least 18 on the first day of the event (otherwise ask league leadership before registering)

## Application, part 2: full application (by 2027-01-24)

### Application video (no viewable video = not qualified)

- [ ] At most **5 minutes**
- [ ] Shows a **physical** robot playing soccer **autonomously**; no wires if possible
- [ ] Uploaded as a link (YouTube preferred); viewable in modern browsers, worldwide, and it stays up after the competition
- [ ] No copyrighted music (YouTube may block it for the reviewers)
- [ ] Link entered in the portal and in the TDP's `\video{}`

The call's **recommended skills** for the video, with our status:

| Skill | Status on the K1 |
|---|---|
| Find a ball at an unknown position | Not started on the K1. Ball detection exists for our own robot (`humanoid_vision` on `main`, `perception/humanoid_ball_chase` on `feat/platform-abstraction`) |
| Walk to the ball | Booster's walk works in simulation (`booster/k1_walk.py`); first runs on the robot via `booster_deploy` are pending. A ball-relative walk controller still needs writing |
| Line up at the ball to kick | Stance gate works in simulation (`booster/k1_mjlab/stance_gate.py`). It needs an approach that puts the ball within ~10 cm of the clip's strike point |
| Kick the ball towards the goal | `booster/policies/k1_kick.pt`, **simulation only**. It can't aim yet (Stage 3 is set up but not trained), and it was trained with no robot randomization, on a size 1 ball, on a flat floor |
| Pass to another player | Not started. Needs aiming and a second robot |
| Avoid other robots | Not started |
| Get up after a fall | Unknown for the K1. Check whether Booster's firmware provides a get-up |

Also welcome in the video: localization on the field, and footage of real games.

### Team Description Paper (TDP)

- [ ] Uses the **official template** (`HSL_TDP_template.tex`). Papers in any other format are **desk-rejected**
- [ ] Title page: team name, division (Middle), authors (not the whole team), `\video{}` link, `\software{}` link if we release code
- [ ] **Reused software declaration**: every significant third-party component, with its scope, original author and a link. At least:
  - [ ] Booster's walking policy `k1_walk.pt` and `booster_deploy` (Booster Robotics, Apache-2.0)
  - [ ] The K1 model from `booster_assets` (Booster Robotics, BSD-3)
  - [ ] Walking reward terms borrowed from `booster_gym`
  - [ ] mjlab and rsl_rl (training)
  - [ ] GVHMR and GMR (video to K1 motion, for the kick clips)
  - [ ] Cite the task-gated kick design we follow (arXiv 2609.38852)
  - [ ] Anything else we use for vision, localization or behavior
- [ ] **Hardware specification table** (template macros), one per robot type. For an unmodified K1, manufacturer data is enough: photo, platform name, height, weight, arm and leg length, DoF per chain, actuator models and wattage, sensors with **exact part numbers** ("6-DoF IMU" is not accepted), computer, materials, other electronics, battery, open-source link, physical stop mechanism
- [ ] **Free-form part: at most 4 pages**, not counting references
  - New team: the scientific side of our system, our research focus, and the contributions we will use at the competition
  - If the team has taken part in HSL, Humanoid League or SPL before, instead: lessons learned, main challenges, planned changes and how far along they are, our impact on the league and on our university, and our "research-publishable" contributions (code, papers, data sets, infrastructure)
- [ ] Mostly new text. Cite any reuse of earlier TDPs; resubmitting last year's TDP is desk-rejected
- [ ] Nothing confidential: qualified teams' materials are published on the HSL website

Possible contributions to highlight: the task-gated kick that leaves Booster's walk untouched,
kick clips made from our own videos, the stance gate, and the kick success table.

### Letter of commitment

- [ ] One page, addressed to the HSL Technical Committee (template in the TDP-Template repo)
- [ ] We commit to take part in RoboCup 2027 HSL
- [ ] We commit to providing a referee who knows the rules, at least one per division we enter, available on their own (they may be refereeing while we play)
- [ ] Signed by the team leader (by hand or digital signature); submitted as PDF, JPEG or PNG
- [ ] Mention any doubts about attending (funding, visas). Withdrawing after early registration opens hurts future applications

### Other fields in the portal

- [ ] Email addresses of **two reviewers** from our team (they must review two other teams between 01-27 and 02-10)

## Needed at the competition (start before June)

These aren't needed to qualify, but the robot can't play a game without them.

- [ ] **GameController client** on every robot. No branch of this repo has one yet. Protocol (header `RoboCupGameControlData.h`, struct version 20):
  - Receive the control messages: UDP broadcast, port **3838**, 2 Hz (5 Hz while play is stopped), header `RGme`
  - Send status messages: UDP unicast to the GameController, port **3939**, between **0.5 and 2 Hz**, header `RGrt`, return struct version 4
  - After a `playing` transition the messages may keep showing the old state for up to 10 s; the robot must cope with that
  - A penalized robot may not move, except to stand up or sit down
- [ ] **Team communication**: UDP **broadcast only**, port 10000 + our team number, payload ≤ **512 bytes**, at most **12,000 messages per game** (counted in `ready`, `set` and `playing`). Going over the limit cancels **all our goals in that game**. No ad-hoc wireless and no unicast between robots
- [ ] All processing and sensing on the robot (no off-board sensing or processing)
- [ ] Emergency stop shown at inspection; the remote e-stop must be clearly marked and worn by the handler or kept in our technical area
- [ ] People for these roles: referee (from the letter of commitment), 1–2 robot handlers, GameController contact (not a handler), captain
- [ ] Fitness tests to practise: fastest walk across the field, kick accuracy (ball on the edge of the goal area, kicks to the centre mark and both far corners, 60 s per kick), get-up from front and back (timed from a button press; must then stand still for 3 s)

To test the client, run the real GameController on a laptop (binaries on its GitHub releases page).
Its `game_controller_py` package runs a whole game with the auto-referee in a simulator.

## Suggested plan

| When | Focus |
|---|---|
| By 12-27 | Pre-application. Agree on team name, home page and team leader |
| Late Dec | Walk on the real K1 through `booster_deploy`; standing kick on a gantry; buy a FIFA size 3 and a size 4 ball |
| Early Jan | Ball detection on the K1's camera, walk to the ball, line up, kick. Retrain the kick with randomization and the size 3/4 ball |
| Mid Jan | Record the video (approach and kick at minimum; get-up if we can); write the TDP and the letter |
| 01-24 | Submit. Then plan the two reviews |
| Feb–June | GameController client, team communication, localization, robot avoidance, passing, fitness tests |
