Two facts about the IMSDK container on the same IQ-9075, captured on 2026-12-10 (board_facts.log): the image's size as docker reports it (3.99 GB) and the
qtimlpostprocess `results` property (default 5, range 0 to 50), which is where the guide's
"IMSDK's cap of 50 boxes" comes from. This project runs the same image
(scripts/start_container.sh).
