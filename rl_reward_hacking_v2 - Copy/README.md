How to run:
1. Download and extract .zip. You probably already did if you're reading it.
2. Get the models folder: https://drive.google.com/drive/folders/1CjYvbLWe4Qpoy9pUWzgvk36aWWEkQt7B?usp=sharing
3. Put the models folder in the root folder (rl_reward_hacking_v2)

The required project structure (for clarity):

rl_reward_hacking_v2/
│
├── models/
│   ├── original_7x7/
│   ├── intermediate_9x9/
│   └── latest_9x9/
│
├── results_initial/
├── results_intermediate/
├── final_results/
├── visualization/
├── requirements.txt
...


3. Open the terminal in the root folder.
4. In Windows, run:

python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run visualization/app.py


On macOS/Linux, the activation command is:
source .venv/bin/activate


5. If something doesn't work, remember:
https://softdevlead.com/wp-content/uploads/2024/05/It-Works-on-My-Machine.jpg