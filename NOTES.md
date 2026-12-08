# Personal Notes: What bugs I encountered and what I learned during this project.

## Section 1: Performance Metrics

- What did I expect this function to return vs. what it returned?

  I expected that it would return the performance metrics like CAGR, Sharpe ratio, Sortino ratio, the MAX Drawdown. But instead i got the same error that I was stuck on for 2 days. (NameError because rf, mar & confidence variables were not defined)

- What's one thing that broke, and how did I find the cause?

  The app kept crashing with "NameEroor: name "rf" is not defined". I later found out with the help of claude (I just gave it all my files and asked it, where is the bug. I tried doing it on my own for 2 days but I couldn't find the cause) that sidebar inputs for the risk parameters kept getting removed during data loading rewrite. I manually fixed by restoring them before the metrics computation. This took the most time in this project, since I'm not that good at Python compared to C++.

- What concept do I still not fully get?

  None - the metrics computation is straightforward once the inputs are defined.



## Section 2: Equity Curve

- What did I expect this function to return vs. what it returned?

  I expected to have Plotly to show cumulative returns instead i got old or stale data from previous files upload when I switched to a new file. Lovely stuff. 
  
- What's one thing that broke, and how did I find the cause?

  Equity curve was showing the wrong data after I uploaded a second CSV file, the cause was that session_state.data wasn't being cleared when file hash changed. So, I had old data when i uploaded new data, and even when
  I cleared cache, it still didn't fix it. What did fix it though is clearing all session_state keys and cache on every new upload. This probably made the code run slower but I don't know how to fix that and I'm not going to use AI to 
  help. 

- What concept do I still not fully get?

  None - the equity curve plotting works correctly with the fresh data.



## Section 3: Drawdowns

- What did I expect this function to return vs. what it returned?

  I expected the underwater chart and the drawdown details to be shown but I got the same error as in Section 2 with the previous file data showing up.

- What's one thing that broke, and how did I find the cause?

  Again same root problem as Section 2- equity curse. The session_state was not being cleared on every new upload. Fixed it with the same session_state clearing mechanic.

- What concept do I still not fully get?

  None - drawdown calculations are correct once data is fresh.



## Section 4: Rolling Metrics

- What did I expect this function to return vs. what it returned?

  What I expected is for the rolling sharpe, volatility, beta & correlation plots to show up but what I got instead is a crash. The issue was that the rolling window was bigger than the data length. Again lovely stuff, took
  me a while to figure out!

- What's one thing that broke, and how did I find the cause?

  It was a easy fix, I just had to add `rolling_window = min(rolling_window, len(df) - 1)` to essentally clamp the window to the available data length. I thought I had to change the code structure or even add another file to fix this
  but nope.

- What concept do I still not fully get?

  None - rolling window clamping is straightforward.



## Section 5: Benchmark-Relative Performance

- What did I expect this function to return vs. what it returned?

  Had no issues here, I understood the basic concepts of benchmark Relative performance, I just watched a couple of youtube videos and went on coding discord server & finance one for help. But it was pretty easy i'd say.

- What's one thing that broke, and how did I find the cause?

  Had the same NameEroor bug as I did in the performance metrics section with -rf undefined but I fixed it by restoring sidebar inputs.

- What concept do I still not fully get?

  None - CAPM metrics are computed correctly.



# Section 6: Factor Models

- What did I expect this function to return vs. what it returned?

  I expected the CAPM, FF3, FF5 regression results with the uploaded CSV file data but I found out that it was using synthetic values even when I uploaded data.

- What's one thing that broke, and how did I find the cause?

  Factor models were running on synthetic values and factors with uploaded data, I fixed it by only using synthetic factors with sample data and showing a error message when no factor file was uploaded with real data.
  I had the same bug happen (it was using the test data that i generated when I was first testing the Quant Tear Sheet project).

- What concept do I still not fully get?

  None - factor model logic is clear after the fix.



# Section 7: Forward-Looking Risk

- What did I expect this function to return vs. what it returned?

  I expected the Monte Carlo Sim results and the stress test but again ran into the same issue as I did on section 2. I got stale data from my old upload and also test data. 

- What's one thing that broke, and how did I find the cause?

  Same cause, it was session_state not being defined and I fixed it with session_state clearing on every new upload.

- What concept do I still not fully get?

  None - Monte Carlo and stress test work correctly with fresh data.



# Additional Notes: Data Loading Issues

# Major Bug: Stale Data on File Upload

- Expected: Metrics to update when uploading a different CSV. Got: Banner updated but metrics stayed identical to first file.

- Cause: session_state.data wasn't cleared when file_id changed, and @st.cache_data was keyed incorrectly.

- Fix: (1) Read file once with getvalue() and parse from BytesIO, (2) Compute MD5 hash of bytes, (3) Clear all session_state keys and cache when hash changes, (4) Removed @st.cache_data from load_data since clearing happens in app.py.

- Lesson: Streamlit reruns the entire script on every interaction, so session_state must be explicitly managed, and file objects shouldn't be cached directly.

##For the (# Major Bug: Stale Data on File Upload), I used Ai to summarize what the issues that I ran into other than that The code and this whole notes files is done by me. I don't really like to use Ai, not that AI is bad. But 
##I'm new to coding and making projects. Using AI to code for me and make everything for me, sort of defeats the point of making projects and learning. But I do use AI from time to time to explain concepts if I don't find an explination 
##to said concepts. 

###Other than the project was fun to make, it took me a 3 weeks to fully finish it. Not going to lie, it was hard but I like programming in languages that I'm not familiar in. I mostly code in C++.
## If you need any help setting it up or if you have a question let me know. Email me at souhailamharech2@gmail.com.
## & if you are a recruiter, please get me an internship. I need one <33


