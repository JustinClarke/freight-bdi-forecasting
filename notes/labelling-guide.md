# Labelling guide (shared by LLM labellers and the zero-shot model)

Each headline gets four labels. Judge from the headline only, as a dry bulk shipping analyst would.

## 1. freight_effect: what does this news do to dry bulk freight rates (BDI)?
- `up`: pushes rates up. Examples: route closures/attacks forcing longer voyages (Red Sea, Suez, Panama drought), port congestion tying up ships, strong Chinese iron ore/coal/grain imports, rising rates reported, fleet shortages, more scrapping.
- `down`: pushes rates down. Examples: weak Chinese demand, falling imports/exports, rates falling, too many new ships (oversupply), canals reopening/congestion easing, export bans.
- `none`: no clear effect on dry bulk freight, or unrelated (containers-only, politics, company news with no market angle).

## 2. general_sentiment: ordinary financial tone, ignoring shipping logic
- `positive` / `negative` / `neutral`. This is what FinBERT is meant to measure, so it is used to check FinBERT on its own terms.

## 3. is_disruption: 1 or 0
1 if the headline is about something that slows ships or blocks routes: canal/strait problems, attacks, piracy, war affecting shipping, sanctions on shipping, strikes, congestion, port closures, severe weather, low river/canal water. Otherwise 0.

## 4. topic: exactly one of
- `disruption`: route/canal/strait problems, attacks, war, weather, strikes
- `port_congestion`: queues, waiting times, port delays
- `china_demand`: China's economy, steel output, property, stimulus
- `commodity_trade`: iron ore / coal / grain volumes, exports, imports, prices, harvests
- `freight_market`: freight rates, BDI, shipping market reports
- `fuel_energy`: bunker fuel, oil, energy prices
- `fleet_supply`: newbuilds, orders, scrapping, ship sales, fleet size
- `other`: anything else

## Edge-case rules (added after the first labelling round, to make batches consistent)
- **Ukraine / Black Sea grain:** deal agreed, corridor open, ships sailing = `up` (cargo released). Deal threatened, collapsed, ports attacked so exports stop = `down` (cargo lost). `is_disruption` = 1 either way.
- **Red Sea / Suez / Panama:** attacks, diversions, canal restrictions = `up`. Ships returning, canal reopening, ceasefire clearly restoring transits = `down`. Unclear outcome = `none`.
- **Exports cut at the source** (export port closed like Baltimore, low river water stopping barges, export bans, mine/mill output halted) = `down`: cargo is lost, ships are not tied up. Ships stuck queuing = `up`.
- **Container-only or tanker-only news** = `none`, even when `is_disruption` = 1.
- **Fleet:** one ship delivered, ordered or sold = `none`. Large orders, orderbook growth, "fleet expansion" = `down`. Scrapping/demolition rising = `up`.
- **China:** steel mills cutting output, property slump = `down`, even if the iron ore price rises on it. Stimulus, rising steel output or imports = `up`.
- **general_sentiment** follows ordinary financial tone only; never let shipping logic change it.
