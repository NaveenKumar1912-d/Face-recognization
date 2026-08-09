"""
Rewards and Discount Engine for Face Recognition-Based Smart Shopping System.
Handles membership discount calculations and loyalty reward point accumulation based on config.py rules.
"""

from config import MEMBERSHIP_TIERS
import database

def get_membership_info(membership_tier):
    """Retrieve configuration dictionary for given membership tier."""
    tier = membership_tier.capitalize() if isinstance(membership_tier, str) else "Silver"
    return MEMBERSHIP_TIERS.get(tier, MEMBERSHIP_TIERS["Silver"])

def calculate_discount(subtotal, membership_tier):
    """
    Calculate automatic discount based on recognized customer's membership tier.
    Returns:
        discount_pct (float): Discount percentage
        discount_amount (float): Calculated discount currency value
        final_amount (float): Payable subtotal after discount
    """
    if subtotal <= 0:
        return 0.0, 0.0, 0.0

    tier_info = get_membership_info(membership_tier)
    discount_pct = tier_info["discount_pct"]
    discount_amount = round((subtotal * discount_pct) / 100.0, 2)
    final_amount = round(subtotal - discount_amount, 2)

    return discount_pct, discount_amount, final_amount

def calculate_loyalty_points(final_amount, membership_tier):
    """
    Calculate loyalty points earned on final paid bill amount.
    Rules:
    - Silver: 1 point per ₹10 spent
    - Gold: 2 points per ₹10 spent
    - Platinum: 3 points per ₹10 spent
    """
    if final_amount <= 0:
        return 0

    tier_info = get_membership_info(membership_tier)
    points_per_unit = tier_info["points_per_unit"]
    unit_amount = tier_info["unit_amount"]

    # Calculate units of spending (e.g. ₹900 / 10 = 90 units)
    units = int(final_amount // unit_amount)
    points_earned = units * points_per_unit

    return points_earned

def get_updated_loyalty_points(current_points, points_earned):
    """Compute new cumulative loyalty points total."""
    return current_points + points_earned
