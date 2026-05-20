import streamlit as st

def card(title, tags, body_html, formula=None):
    tags_html = "".join(f"<span class='theory-tag'>{t}</span>" for t in tags)
    formula_html = f"<div class='formula'>{formula}</div>" if formula else ""
    st.markdown(f"""
    <div class='theory-card'>
        <h3>{title}</h3>
        {tags_html}
        {formula_html}
        <p>{body_html}</p>
    </div>
    """, unsafe_allow_html=True)

def show():
    st.markdown("<div class='hero-title'>Theory <span class='hero-accent'>Guide</span></div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-sub'>Every concept used in RegressionX — explained clearly, with formulas and intuition.</div>", unsafe_allow_html=True)

    tabs = st.tabs([
        "📐 Regression Basics",
        "📊 Model Metrics",
        "🔢 Multiple Regression",
        "🔬 Outliers & Anomalies",
        "📉 Residuals & Diagnostics",
    ])

    # ── TAB 1 ──────────────────────────────────────────────────
    with tabs[0]:
        st.markdown("<div class='section-header'>Regression Fundamentals</div>", unsafe_allow_html=True)

        card("What is Regression?", ["Core Concept","Supervised Learning"],
            """Regression is a statistical method that finds the mathematical relationship between a 
            <b>dependent variable</b> (what you want to predict — called Y) and one or more 
            <b>independent variables</b> (inputs — called X). The goal is to fit a function to observed 
            data so you can predict outcomes for new, unseen values.<br><br>
            <b>Example:</b> predict a house's price (Y) based on its size in sq ft (X). Regression 
            finds the best mathematical rule describing how price changes as size changes.<br><br>
            Regression is one of the most widely used techniques in statistics, machine learning, 
            economics, biology, and engineering.""")

        card("Linear Regression", ["Linear","Prediction Line","Supervised"],
            """Linear regression assumes a <b>straight-line relationship</b> between X and Y. 
            It finds the line that best passes through all your data points by minimizing the total 
            prediction error (using the Least Squares method).<br><br>
            The line is fully defined by two numbers:<br>
            • <b>Slope (m)</b> — how steep the line is (rate of change)<br>
            • <b>Intercept (b)</b> — where the line crosses the Y-axis (value when X = 0)<br><br>
            Once you have m and b, you can predict Y for any value of X by plugging it into the equation.""",
            "Y = m·X + b\n\nm = slope  (how much Y changes per 1-unit increase in X)\nb = intercept  (value of Y when X = 0)")

        card("Slope (m)", ["Coefficient","Rate of Change"],
            """The slope tells you <b>how much Y changes for every 1-unit increase in X</b>.<br><br>
            • Slope = 80 → each additional sq ft of house size adds $80,000 to the price<br>
            • <b>Positive slope</b>: Y increases as X increases (e.g. study hours vs exam score)<br>
            • <b>Negative slope</b>: Y decreases as X increases (e.g. car age vs car value)<br>
            • <b>Slope near 0</b>: X has very little effect on Y<br><br>
            The slope is calculated by finding the ratio of how much Y spreads relative to X across all data points.""",
            "m = Σ[(Xᵢ - X̄)(Yᵢ - Ȳ)] / Σ[(Xᵢ - X̄)²]\n\nX̄ = mean of all X values\nȲ = mean of all Y values")

        card("Intercept (b)", ["Baseline","Y-Intercept"],
            """The intercept is the <b>predicted value of Y when X = 0</b>. It anchors the regression 
            line on the Y-axis.<br><br>
            In many real-world models the intercept doesn't have a meaningful standalone interpretation 
            — for example, a house with 0 sq ft doesn't exist. But mathematically, it's critical for 
            positioning the line correctly.<br><br>
            In some models it does make sense: in a salary-vs-experience model, the intercept represents 
            the estimated starting salary for someone with zero years of experience.""",
            "b = Ȳ - m·X̄")

        card("Least Squares Method", ["Core Algorithm","Optimization"],
            """The Least Squares method is the algorithm that finds the <b>best-fit regression line</b>. 
            It works by minimizing the sum of squared vertical distances from each data point to the line.<br><br>
            <b>Why squared distances?</b><br>
            • Squaring makes all errors positive (so positive and negative errors don't cancel)<br>
            • Squaring penalizes large errors more heavily than small ones<br>
            • The squared form allows calculus to give exact closed-form solutions<br><br>
            The result is a line that is as close as possible to all data points simultaneously.""",
            "Minimize: Loss = Σ(Yᵢ - Ŷᵢ)²\n\nYᵢ  = actual observed value\nŶᵢ  = model's predicted value\nDifference (Yᵢ - Ŷᵢ) = residual (prediction error)")

        card("Prediction Line (Regression Line)", ["Visualization","Forecasting"],
            """After computing slope and intercept, we draw the <b>regression line</b> through the data. 
            This line can be extended in both directions to make predictions for new X values.<br><br>
            <b>Interpolation</b>: predicting within the observed data range — generally reliable.<br>
            <b>Extrapolation</b>: predicting far outside the data range — risky, the pattern may not hold.<br><br>
            In RegressionX, the gold star (⭐) on the chart marks exactly where your slider-selected X 
            value falls on the regression line, showing the predicted Y in real time.""")

    # ── TAB 2 ──────────────────────────────────────────────────
    with tabs[1]:
        st.markdown("<div class='section-header'>Evaluating Model Quality</div>", unsafe_allow_html=True)

        card("R² Score (Coefficient of Determination)", ["Key Metric","Model Fit","Range: 0 to 1"],
            """R² is the single most important metric for regression. It answers: <b>what percentage of 
            the variation in Y does the model explain?</b><br><br>
            <b>R² = 1.0</b> → perfect fit, model explains 100% of variation (rare in real data)<br>
            <b>R² = 0.85</b> → good fit, 85% of variation is explained<br>
            <b>R² = 0.50</b> → moderate fit, 50% explained — the rest is noise<br>
            <b>R² = 0.0</b> → the model is no better than simply predicting the mean of Y<br>
            <b>R² < 0</b> → model is worse than predicting the mean (very bad)<br><br>
            Rule of thumb: R² > 0.9 = excellent · 0.7–0.9 = good · 0.5–0.7 = moderate · < 0.5 = weak""",
            "R² = 1 - (SS_res / SS_tot)\n\nSS_res = Σ(Yᵢ - Ŷᵢ)²   ← sum of squared residuals (model error)\nSS_tot = Σ(Yᵢ - Ȳ)²    ← total variance in Y\n\nWhen SS_res is small, R² is close to 1 → good model")

        card("RMSE — Root Mean Squared Error", ["Error Metric","Same Units as Y"],
            """RMSE tells you the <b>average prediction error in the original units of Y</b>. 
            It is the most interpretable error metric for regression.<br><br>
            If predicting house prices and RMSE = 15,000 → on average the model is off by about $15,000.<br><br>
            RMSE penalizes large errors more than small ones (because of squaring), so it is sensitive to outliers.
            <b>Lower RMSE = better model.</b> Always interpret RMSE relative to the scale of Y 
            (an RMSE of 15,000 on prices is excellent; on exam scores out of 100, it would be terrible).""",
            "RMSE = √[ Σ(Yᵢ - Ŷᵢ)² / n ]\n\nn = number of data points\nUnits = same as Y  (e.g. dollars, degrees, kg)")

        card("MSE — Mean Squared Error", ["Loss Function","Optimization Target"],
            """MSE is the average of squared prediction errors. It is the <b>loss function</b> that the 
            regression algorithm actually minimizes during training — finding the slope and intercept that 
            make MSE as small as possible.<br><br>
            MSE is not as interpretable as RMSE because the units are squared (e.g., dollars²). 
            RMSE is simply √MSE, restoring the original units. 
            Both measure model error — RMSE is easier to interpret, MSE is easier to optimize mathematically.""",
            "MSE = Σ(Yᵢ - Ŷᵢ)² / n\n\nNote: MSE units = Y² (e.g. dollars squared)\nRMSE = √MSE  →  units = Y  (more interpretable)")

        card("MAE — Mean Absolute Error", ["Error Metric","Outlier Robust"],
            """MAE measures the average of the <b>absolute (unsigned) prediction errors</b>. 
            Unlike RMSE, it treats all errors equally with no extra penalty for large ones.<br><br>
            <b>When to use MAE:</b> when outliers exist and you don't want them to dominate the error metric.<br>
            <b>When to use RMSE:</b> when large errors are especially bad and should be penalized more.<br><br>
            Example: predicting delivery times. A 1-hour error and a 5-hour error. 
            RMSE penalizes the 5-hour error 25× more; MAE penalizes it only 5×.""",
            "MAE = Σ|Yᵢ - Ŷᵢ| / n\n\n|·| = absolute value (always positive)\nUnits = same as Y")

        card("Adjusted R²", ["Advanced Metric","Multiple Regression"],
            """Regular R² always increases (or stays the same) when you add more features — even useless ones. 
            Adjusted R² <b>penalizes unnecessary features</b>, decreasing if a new variable doesn't meaningfully 
            improve the model.<br><br>
            This makes Adjusted R² the better metric for comparing multiple regression models with different 
            numbers of features. Use R² for simple interpretation; use Adjusted R² when comparing models.""",
            "Adj. R² = 1 - [(1 - R²)(n - 1) / (n - k - 1)]\n\nn = number of data points\nk = number of predictor variables")

    # ── TAB 3 ──────────────────────────────────────────────────
    with tabs[2]:
        st.markdown("<div class='section-header'>Multiple Regression Concepts</div>", unsafe_allow_html=True)

        card("What is Multiple Regression?", ["Multiple Variables","Extension of Linear"],
            """Multiple regression extends linear regression by using <b>two or more predictor variables</b> 
            (X₁, X₂, X₃, ...) to predict Y. Each variable gets its own coefficient.<br><br>
            <b>Example:</b> predicting house price using size AND number of bedrooms AND house age — all three 
            together give a better prediction than any one alone.<br><br>
            The model still fits a straight line — but now it's a hyperplane in multiple dimensions 
            (a flat surface in 3D space for 2 predictors, or higher-dimensional for more).""",
            "Y = b₀ + b₁·X₁ + b₂·X₂ + b₃·X₃ + ... + ε\n\nb₀ = intercept\nb₁, b₂, b₃ = coefficients for each feature\nε = error term (unexplained variation)")

        card("Regression Coefficients", ["Interpretation","Each Feature"],
            """Each coefficient (b₁, b₂, ...) in multiple regression tells you <b>how much Y changes 
            for a 1-unit increase in that variable, while holding all other variables constant</b>.<br><br>
            This "holding others constant" part is critical — it isolates the effect of each variable.<br><br>
            Example: in a house price model, b₁ = 0.08 for size means each additional sq ft adds 
            $80 to the price, assuming the number of bedrooms and house age don't change.""")

        card("Feature Importance (Standardized Coefficients)", ["Comparison","Normalized"],
            """Raw coefficients can't be directly compared — size in sq ft and number of bedrooms have 
            completely different scales. To fairly compare feature importance, we <b>standardize</b> 
            (normalize) all features to have mean=0 and std=1 first.<br><br>
            The resulting standardized coefficients show which feature has the <b>biggest relative effect</b> 
            on Y. A larger absolute standardized coefficient = stronger predictor.<br><br>
            In RegressionX, the Feature Importance bar chart uses standardized coefficients — 
            green = positive effect, red = negative effect.""",
            "Standardize: Xᵢ_scaled = (Xᵢ - mean(X)) / std(X)\n\nFit model on scaled features → get standardized coefficients\nNow coefficients are comparable regardless of original units")

        card("Multicollinearity", ["Problem","Multiple Regression"],
            """Multicollinearity occurs when two or more predictor variables are <b>highly correlated with each other</b>. 
            This creates a problem: if X₁ and X₂ move together, it becomes mathematically impossible to 
            separate their individual effects on Y.<br><br>
            <b>Signs of multicollinearity:</b><br>
            • R² is high but individual coefficients have very large standard errors<br>
            • Adding/removing one variable drastically changes other coefficients<br>
            • VIF (Variance Inflation Factor) > 10 is a warning sign<br><br>
            <b>Fix:</b> remove one of the correlated variables, or use regularization (Ridge regression).""")

        card("Overfitting in Multiple Regression", ["Model Selection","Too Many Features"],
            """Adding too many features to a model causes <b>overfitting</b> — the model memorizes the 
            training data including its noise, and performs poorly on new data.<br><br>
            Signs: R² on training data is very high, but Adjusted R² drops or test R² is much lower.<br><br>
            Fixes:<br>
            • Use Adjusted R² instead of R² for model comparison<br>
            • Apply regularization (Ridge/Lasso regression)<br>
            • Use cross-validation to honestly estimate performance<br>
            • Apply feature selection — only keep variables that truly help""")

    # ── TAB 4 ──────────────────────────────────────────────────
    with tabs[3]:
        st.markdown("<div class='section-header'>Outlier Detection Methods</div>", unsafe_allow_html=True)

        card("What is an Outlier?", ["Core Concept","Data Quality"],
            """An outlier is a data point that is <b>significantly different from the rest of the data</b>. 
            It sits far away from where most observations cluster.<br><br>
            Outliers can arise from:<br>
            • <b>Data entry errors</b>: a salary entered as $5,000 instead of $50,000<br>
            • <b>Measurement errors</b>: a faulty sensor recording -50°C on a warm day<br>
            • <b>Genuine extreme values</b>: a celebrity's salary in a dataset of regular employees<br>
            • <b>Different populations</b>: mixing data from two distinct groups<br><br>
            Always investigate outliers before removing them — some represent real, important phenomena.""")

        card("Z-Score Method", ["Outlier Detection","Standard Deviations","Threshold-Based"],
            """The Z-score measures <b>how many standard deviations a data point is from the mean</b>.<br><br>
            Z = 0 → point is exactly at the mean<br>
            Z = 2 → point is 2 standard deviations above the mean<br>
            Z = -3 → point is 3 standard deviations below the mean<br><br>
            <b>Common threshold:</b> |Z| > 3 flags a point as an outlier. By the 68-95-99.7 rule, 
            99.7% of normally distributed data falls within 3 standard deviations — so |Z| > 3 is genuinely unusual.<br><br>
            <b>Limitation:</b> Z-score assumes data is roughly normally distributed. It also uses the mean and 
            std which are themselves affected by outliers (circular problem). Use IQR for robustness.""",
            "Z = (X - μ) / σ\n\nμ = mean of the dataset\nσ = standard deviation\n|Z| > 3.0 → flagged as outlier  (adjust threshold as needed)")

        card("IQR Method — Interquartile Range", ["Outlier Detection","Robust","Non-Parametric"],
            """The IQR method is <b>more robust than Z-score</b> because it doesn't assume a normal 
            distribution and uses the median-based spread rather than mean-based spread.<br><br>
            <b>How it works:</b><br>
            1. Find Q1 (25th percentile) and Q3 (75th percentile)<br>
            2. IQR = Q3 - Q1 (the "middle 50%" spread of the data)<br>
            3. Anything below Q1 - 1.5×IQR or above Q3 + 1.5×IQR is an outlier<br><br>
            The 1.5 multiplier is Tukey's standard — it captures about 99.3% of normally distributed data. 
            A stricter version uses 3×IQR (only extreme outliers).""",
            "IQR = Q3 - Q1\n\nLower fence = Q1 - 1.5 × IQR\nUpper fence = Q3 + 1.5 × IQR\n\nOutlier: X < Lower fence  OR  X > Upper fence")

        card("Box Plot (Box-and-Whisker Plot)", ["Visualization","Distribution Summary","5-Number Summary"],
            """A box plot gives a complete visual summary of a dataset's distribution in one chart:<br><br>
            • <b>Box</b>: spans Q1 to Q3 (contains the middle 50% of data)<br>
            • <b>Line inside box</b>: median (Q2 — 50th percentile)<br>
            • <b>Whiskers</b>: extend to the furthest point within 1.5×IQR of Q1/Q3<br>
            • <b>Dots beyond whiskers</b>: outliers — plotted individually<br>
            • <b>Mean marker</b>: often shown as a dashed line or diamond inside the box<br><br>
            If the median is far from the center of the box → skewed distribution. 
            Box plots are excellent for comparing distributions side by side across groups.""")

        card("Effect of Outliers on Regression", ["Impact","Model Distortion"],
            """Outliers can severely distort regression models in two ways:<br><br>
            <b>High Leverage Points</b>: data points with extreme X values that pull the regression 
            slope toward them — like a lever arm. They change the slope dramatically.<br><br>
            <b>Influential Points</b>: points that, if removed, would significantly change the 
            regression line. Cook's Distance is a measure of this influence.<br><br>
            Always visualize scatter plots and residual plots before trusting regression results. 
            If outliers are errors → remove them. If they're real data → investigate further 
            or use robust regression methods that are less sensitive to extreme values.""")

        card("When to Remove vs Keep Outliers", ["Decision Guide","Best Practice"],
            """<b>Remove the outlier if:</b><br>
            • It's clearly a data entry or measurement error<br>
            • It belongs to a different population than the rest<br>
            • You have strong domain knowledge that it's invalid<br><br>
            <b>Keep the outlier if:</b><br>
            • It represents a real, valid extreme event<br>
            • It's the most interesting data point (e.g. a record-breaking sale)<br>
            • Removing it would bias your model toward normal cases only<br><br>
            <b>Always document your decision</b> — note which outliers you removed and why. 
            Silently removing data without justification is a form of data manipulation.""")

    # ── TAB 5 ──────────────────────────────────────────────────
    with tabs[4]:
        st.markdown("<div class='section-header'>Residuals, Diagnostics & Assumptions</div>", unsafe_allow_html=True)

        card("Residuals (Prediction Errors)", ["Core Concept","Error Term"],
            """A residual is the <b>difference between the actual observed value and the model's predicted value</b> 
            for each data point. It is the "leftover" variation that the model couldn't explain.<br><br>
            • <b>Positive residual</b>: model under-predicted (actual > predicted)<br>
            • <b>Negative residual</b>: model over-predicted (actual < predicted)<br>
            • <b>Residual = 0</b>: perfect prediction for that point (rare)<br><br>
            In a well-fitted model, residuals should be: small in magnitude, randomly distributed 
            (no pattern), and centered around zero. Any systematic pattern in residuals signals a problem.""",
            "Residual (eᵢ) = Yᵢ - Ŷᵢ\n\nYᵢ  = actual value\nŶᵢ  = predicted value (model output)\neᵢ  = error (residual)")

        card("Residual Plot", ["Diagnostic Chart","Model Validation"],
            """A residual plot shows <b>residuals on the Y-axis vs. fitted (predicted) values on the X-axis</b>. 
            It is the most important diagnostic chart in regression analysis.<br><br>
            <b>What to look for:</b><br>
            ✅ <b>Random scatter around 0</b>: model is appropriate, assumptions hold<br>
            ❌ <b>Fan/cone shape</b>: heteroscedasticity — error variance grows with fitted values<br>
            ❌ <b>U-shape or curve</b>: non-linearity — a linear model is wrong, try polynomial<br>
            ❌ <b>Clusters of red dots</b>: some data ranges are consistently over/under-predicted<br><br>
            In RegressionX, green dots = small errors (within 1 std), red dots = large errors.""")

        card("Four Assumptions of Linear Regression", ["Model Validity","Statistical Theory"],
            """For regression results to be valid and trustworthy, four core assumptions must hold:<br><br>
            <b>1. Linearity</b>: the true relationship between X and Y must be linear. 
            Check: scatter plot should show a roughly linear trend.<br><br>
            <b>2. Independence</b>: each observation is independent of others. 
            Violated in time series (e.g. today's value predicts tomorrow's).<br><br>
            <b>3. Homoscedasticity</b>: residuals should have constant variance across all fitted values. 
            Check: residual plot should show uniform scatter width.<br><br>
            <b>4. Normality of residuals</b>: residuals should be approximately normally distributed. 
            Check: histogram of residuals should look bell-shaped and centered at 0.""")

        card("Homoscedasticity vs Heteroscedasticity", ["Assumption","Variance Stability"],
            """<b>Homoscedasticity</b> (desired) = residuals have <b>constant spread</b> regardless of fitted value. 
            The residual plot looks like a horizontal band of uniform width.<br><br>
            <b>Heteroscedasticity</b> (problem) = residual spread <b>changes</b> with fitted values. 
            Classic sign: a cone or fan shape in the residual plot — errors get larger as predictions get larger.<br><br>
            <b>Why it matters:</b> heteroscedasticity makes coefficient standard errors unreliable, 
            which invalidates hypothesis tests and confidence intervals.<br><br>
            <b>Fixes:</b> log-transform Y, use weighted least squares, or use robust standard errors.""")

        card("Normality of Residuals", ["Assumption","Histogram Check"],
            """Regression assumes residuals follow a <b>normal distribution centered at zero</b>. 
            This assumption enables computing valid confidence intervals and p-values.<br><br>
            <b>How to check:</b> plot a histogram of residuals — it should look like a bell curve 
            centered at 0. Or use a Q-Q plot (quantile-quantile plot).<br><br>
            <b>What a skewed residual histogram means:</b> the model systematically over- or under-predicts 
            in certain ranges. A log or square-root transformation of Y often helps.<br><br>
            Note: with large sample sizes (n > 30+), this assumption matters less due to the Central Limit Theorem.""",
            "Ideal: mean(residuals) ≈ 0\nIdeal: residuals ~ Normal(0, σ²)\n\nIf skewed → try log(Y) or sqrt(Y) transformation")

        card("Overfitting vs Underfitting", ["Model Complexity","Generalization"],
            """<b>Underfitting</b>: model is too simple — misses the real pattern. 
            A straight line on clearly curved data. Low R² on both training and test data.<br><br>
            <b>Overfitting</b>: model is too complex — memorizes training data including noise. 
            High R² on training data, but crashes on new test data. Adding too many features causes this.<br><br>
            <b>Good model</b>: similar R² on both training and test data — it has learned the real 
            signal, not the noise. This is called <b>generalization</b>.<br><br>
            Always split your data into train and test sets to detect overfitting honestly.""")

        card("Train / Test Split", ["Validation","Honest Evaluation"],
            """To honestly evaluate a model, <b>never test it on the same data it trained on</b>. 
            The model has already "seen" that data, so its performance on it is optimistic.<br><br>
            Standard split: <b>80% training</b> (model learns), <b>20% test</b> (model is evaluated on unseen data).<br><br>
            Interpretation:<br>
            • High train R², low test R² → overfitting → simplify the model<br>
            • Low train R², low test R² → underfitting → add features or use a different model<br>
            • Similar train and test R² → well-generalized model → ready for real use""",
            "Training set: ~80% of data  →  model learns slope & intercept from this\nTest set:     ~20% of data  →  model is evaluated on this (unseen)\n\nTest R² ≈ Train R²  →  good generalization\nTest R² << Train R² →  overfitting")

        card("Cross-Validation (k-Fold)", ["Advanced Validation","Reliable Estimate"],
            """Cross-validation is a more rigorous version of train/test split. Instead of one fixed split, 
            you split the data into <b>k equal folds</b>, train k times (each time using a different fold as test), 
            and average the results.<br><br>
            <b>Why it's better:</b> every data point gets used for both training and testing across the k rounds. 
            The averaged R² and RMSE are more reliable estimates of true model performance than any single split.<br><br>
            Common choice: k=5 (5-fold) or k=10 (10-fold) cross-validation.""",
            "5-Fold CV:\nFold 1: Train [2,3,4,5] → Test [1]\nFold 2: Train [1,3,4,5] → Test [2]\n...\nFold 5: Train [1,2,3,4] → Test [5]\n\nFinal score = average of 5 test scores")

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class='insight-box' style='text-align:center; font-size:14px;'>
        📖 <b>Tip:</b> Use this Theory Guide alongside the interactive modules — 
        move the sliders and observe how R², RMSE, and residuals respond in real time 
        to build true intuition for these concepts.
    </div>
    """, unsafe_allow_html=True)
