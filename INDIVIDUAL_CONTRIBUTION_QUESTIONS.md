# Individual Contribution Questions

**Important:** This document lists every fact that **cannot** be inferred from repository contents alone and **must be confirmed by the project owner** before filling **Part 8** and **Part 14.4** of [INNOVATION_LAB_PROJECT_DOSSIER.md](INNOVATION_LAB_PROJECT_DOSSIER.md) or presenting to evaluators.

---

## 1. Project Identity & Ownership
1. **Individual or Team Project?** Was this project built individually or by a team? If a team, list every member's name and exact role.
   - *Evidence needed:* Team roster / college project approval sheet / faculty record.
2. **Project Start Date & Timeline:** When did you start building this project, and what were the key milestones? (Workspace timestamps show `2026-01-04`, `2026-01-27`, `2026-02-01`, `2026-03-02`, and `2026-12-22`, with no Git history.)
   - *Evidence needed:* Dated notes, prototype screenshots, earlier folder copies (note `camera - Copy - Copy - Copy` was seen running on port `5000`), or submission logs.
3. **Version Control / Repository:** Do you have a GitHub repository, backup branch, or commit history elsewhere?
   - *Evidence needed:* GitHub URL or commit log (currently `Not Available` because this workspace has no `.git` folder).

## 2. Motivation & Problem Discovery
4. **How did you identify the problem?** Did a specific real-life event, campus issue, hackathon prompt, or research interest trigger this project?
   - *Evidence needed:* Brief personal narrative / problem statement notes.
5. **Was the idea independently initiated by you** or assigned by a faculty member / course / mentor?
   - *Evidence needed:* Assignment brief or independent proposal notes.
6. **Who were the intended end users you spoke with or designed for?** (Did you interview anyone, or is this a prototype targeting hypothetical venue/security users?)
   - *Evidence needed:* Survey/interview notes, if any (do not claim interviews that did not happen).

## 3. Exact Authorship & AI Tool Disclosure
7. **Which modules did you personally write vs scaffold using AI tools?**
   - Note: `.github/copilot-instructions.md` shows a GitHub Copilot checklist for scaffolding the Flask app, face recognition, database, and video processor, and the `2026-12-22` session with Antigravity AI assistant implemented single-shot HD evidence capture, thread locking, DirectShow 720p capture, CLAHE/tiling/rotation crowd mode, zoomed face inset, and this documentation.
   - Clarify your personal role in:
     - Original `app.py` (camera + IP camera + multi-camera routes)
     - Original `face_recognition_module.py` (migrating from `dlib`/`face_recognition` to YuNet/SFace ONNX on `2026-01-27`)
     - `templates/index.html` (UI layout and JS polling)
     - `database.py`, `video_processor.py`, `test.py`, `download_models.py`, `check_cv2.py`
     - Prompting, testing, and validating the `2026-12-22` requirements (camera check, evidence capture, single-shot fix, image clarity feedback, crowd requirements)
   - *Evidence needed:* Honest authorship breakdown + explanation of design choices you can defend live.
8. **Why do earlier copies exist** (e.g. `camera - Copy - Copy - Copy` on port `5000`), and which version do you want to submit as the final Innovation Lab version?
   - *Evidence needed:* Comparison/decision note (note the copy on port `5000` returned `camera_location`, `evidence_location` fields not in this folder).

## 4. Independent Learning & Research
9. **What technologies or concepts did you independently learn beyond your academic curriculum?**
   - Candidate items to confirm *only if genuinely learned*: OpenCV (`VideoCapture`, `FaceDetectorYN`, `FaceRecognizerSF`, `CLAHE`, affine transforms), ONNX model deployment, cosine similarity embeddings, Flask MJPEG streaming, RTSP IP cameras, multi-threading locks, SQLite, frontend `fetch`/DOM APIs.
   - *Evidence needed:* Courses/tutorials/docs studied or live code walkthrough capability.
10. **What happened when you tried `dlib` / `face_recognition`?** (`README.md` mentions Windows CMake issues and `.venv` has `cmake 4.2.1` installed.) Did you hit build errors and independently pivot to YuNet + SFace ONNX?
    - *Evidence needed:* Screenshot/log of the build issue or explanation of how you chose OpenCV Zoo models.
11. **Did you read any research papers or official model documentation** (e.g., YuNet paper, SFace paper, OpenCV Zoo model cards)? If yes, list exact titles/links.
    - *Evidence needed:* Paper titles, URLs, or notes.

## 5. Personal Problem-Solving & Testing
12. **Which bugs/issues did you personally discover and test?** (e.g., discovering duplicate snapshots, poor backlit clarity, phone occlusion testing, multi-camera requirements.)
    - *Evidence needed:* Live demo walkthrough + screenshots of before/after (`detected_4a4f0eff_1797947294.jpg` vs `detected_d895e6bb_1797948014.jpg`).
13. **Have you tested with real IP/RTSP cameras or an actual multi-person crowd?** If yes, what camera models, resolutions, crowd sizes, and results did you observe?
    - *Evidence needed:* Screenshots, logs, or saved captures (note `detected_images/` currently shows single-person webcam captures only).
14. **Can you confirm your Top 5 Individual Contributions** for Part 14.4 of the dossier?
    - *Format:* `[Action verb] + [Specific component/problem] + [Measured/verified result]`.

## 6. Presentation & Evidence Assets
15. **Do you have UI screenshots, a short demo video, or permission to show the test face photos (`uploads/`, `detected_images/`) during the presentation?** (Remember privacy consent for any person appearing in demo images!)
    - *Evidence needed:* Saved screenshots/MP4 demo + consent confirmation for faces shown.
16. **Do you want to delete the earlier duplicate/corrupted test images** in `detected_images/` (e.g., `19:16:02`–`19:16:32` and `19:18:14`) before presenting, or keep them as "before vs after" engineering evidence?
    - *Evidence needed:* Owner preference (keeping `detected_4a4f0eff_1797947294.jpg` and one duplicate pair is great "problem → fix" evidence for evaluators!).
