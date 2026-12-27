# TriageOps

A fine-tuned DistilBERT sorts consumer financial complaints into 24 product and issue classes. When it is unsure, an agent looks up similar past complaints, has an LLM write a short note, and sends the case to a human reviewer with the likely labels. Every model change has to pass an automated evaluation gate.

This is the public static copy of the project. There is no backend here, so the demo replays real recorded runs of the agent and says so. The results, the evaluation gate, drift monitoring and the serving numbers are the real measurements, generated from the project's result files.

Built by Shivi Mehrotra. Data comes from the public CFPB Consumer Complaint Database (a third-party Hugging Face copy).

## Running it

Open `index.html` in a browser, or serve the folder with any static file server. The page is five files and about 120 KB.
