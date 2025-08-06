

 Team Reflection – ACLED Conflict Prediction Project

## 1. What Did You Learn?

This project significantly enhanced my skills across the entire data science pipeline. I learned how to work with messy, real-world data — especially the importance of proper cleaning, parsing date fields, handling missing values, and encoding categorical features for modeling.

Modeling-wise, I developed a strong understanding of building and evaluating classification models, particularly Random Forests. I explored threshold tuning and experimented with balanced classifiers to improve recall for rare high-fatality events.

I also became proficient in developing interactive dashboards using Streamlit, which helped me visualize model performance and allow user-driven predictions. Beyond technical skills, I improved my project management abilities, using GitHub for version control and Git LFS for handling large data files — critical for reproducibility and collaboration, even when working independently.

## 2. What Went Well?

The project was well-structured from the beginning, with clearly defined phases: loading → cleaning → EDA → feature engineering → modeling → optimization → dashboard. This modular approach made it easier to debug and iterate.

The model itself performed better than expected — achieving \~92% accuracy — and the Balanced Random Forest enhanced recall significantly. The dashboard was functional, easy to use, and visually compelling.

Planning ahead, organizing code into separate modules, and maintaining consistent progress allowed me to meet milestones without last-minute pressure. Streamlit integration also proved effective in making the project feel polished and interactive.

## 3. What Was Challenging?

Initially, GitHub was a hurdle, especially with large dataset files. I resolved this by learning how to use Git LFS, which allowed me to manage version control without breaking the repo.

Understanding the ACLED dataset took effort — it contains a large number of variables across countries, regions, actors, and event types. Extracting meaning and structure from this complex data required time and careful exploration.

Streamlit integration caused some friction at first, particularly with local file imports and managing the virtual environment. I overcame this by reorganizing my folder structure, maintaining a `src/` directory for all modules, and adjusting import paths accordingly.

Another big challenge was class imbalance — only \~12% of events were high-fatality. Initially, recall was low, so I tuned the probability threshold and later introduced a Balanced Random Forest to better handle minority class prediction.

## 4. What Would You Do Differently?

If I were to start this project again, I would begin with a more thorough dataset exploration phase — perhaps comparing multiple datasets before committing to ACLED.

I’d also automate more of the data pipeline using Python scripts or Airflow-style workflows, to reduce manual processing steps and make updates easier.

Model experimentation could have started earlier in parallel with EDA. Including XGBoost or LightGBM models from the beginning would have helped assess whether additional accuracy gains were possible.

Finally, I would build a basic version of the dashboard during the mid-stages rather than waiting until the end, so that design and layout could evolve alongside the analysis.

## 5. Final Thoughts

Although I worked independently, this project felt like a real-world team project — I had to wear multiple hats: data engineer, data scientist, ML engineer, visualization designer, and project manager.

I’m especially proud of how cohesive and complete the final output became — with well-organized scripts, high-performing models, comprehensive visualizations, and a fully functional Streamlit dashboard.

The project gave me real confidence in my ability to take a raw dataset and turn it into a deployable, meaningful data product — an essential skill for any aspiring data scientist.


