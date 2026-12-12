The python source code for Columbia University sponsored summer research project for stablecoin valuation adjustment

Stablecoin Value Adjustment (SVA) for Financial Contracts with Stablecoin Payments

This research investigates the financial risks associated with stablecoins, with a particular focus on issuer default risk. Although stablecoins are designed to maintain a stable value relative to the U.S. dollar, holders may still incur losses if the issuer defaults. These losses may arise from delayed redemption or declines in the value of the reserve collateral during the recovery period.

The project develops a quantitative framework for measuring stablecoin issuer default risk for stablecoins that comply with the GENIUS Act regulatory framework. The research introduces the concept of \textbf{Stablecoin Valuation Adjustment (SVA)} for hypothetical stablecoin-denominated financial contracts. Analogous to Credit Valuation Adjustment (CVA) in derivatives pricing, SVA represents the fair-value adjustment to account for the risk of stablecoin issuer default. Within this framework, the fair value of a stablecoin-denominated financial contract is expressed as the value of the equivalent U.S. dollar-denominated risk-free contract, adjusted for both counterparty credit risk through CVA and stablecoin issuer default risk through SVA.

The research defines stablecoin-denominated bonds and interest rate swaps, and demonstrates how issuer default risk can be incorporated into standard valuation frameworks similar to CVA calculation. Under simplified assumption of constant discount rate and constant issuer hazard rate, the research derives closed-form SVA analytical formula for unit stablecoin redemption and for stablecoin bonds. To capture more realistic market dynamics, the study further incorporates the one-factor Hull–White interest rate model and Monte Carlo simulation to model stochastic interest-rate evolution. Numerical integration techniques are used to evaluate expected exposures along each simulated interest-rate path, and the resulting exposures are aggregated to compute SVA for stablecoin swaps. This computational framework provides a practical methodology for valuing financial contracts settled in stablecoins while explicitly accounting for issuer default risk.


src contains the python source code.

